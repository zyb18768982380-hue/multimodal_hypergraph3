import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _configure_hf_endpoint(hf_endpoint: str | None, use_mirror: bool) -> None:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    elif use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _auto_save_name(base_name: str, seed: int) -> str:
    base_name = str(base_name)
    root, ext = os.path.splitext(base_name)
    if not ext:
        ext = ".pth"
    return f"{root}_seed{seed}{ext}"


def _get_train_labels(ds: "MVSASingleDataset") -> List[int]:
    return [int(s.label) for s in ds.samples]


def _get_class_counts(labels: List[int], num_classes: int) -> torch.Tensor:
    counts = torch.zeros(int(num_classes), dtype=torch.float32)
    for y in labels:
        if 0 <= int(y) < int(num_classes):
            counts[int(y)] += 1.0
    return counts


def _build_weighted_sampler(labels: List[int], num_classes: int) -> WeightedRandomSampler:
    counts = _get_class_counts(labels, num_classes=num_classes).clamp(min=1.0)
    weights = torch.tensor([1.0 / float(counts[int(y)].item()) for y in labels], dtype=torch.float32)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def _compute_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    loss_name: str,
    class_counts: Optional[torch.Tensor],
    tau: float,
) -> torch.Tensor:
    loss_name = str(loss_name)
    if loss_name == "ce":
        return F.cross_entropy(logits, y)

    if class_counts is None:
        raise RuntimeError("class_counts is required for loss != 'ce'")

    cc = class_counts.to(device=logits.device, dtype=logits.dtype).clamp(min=1.0)

    if loss_name == "balanced_softmax":
        adj = torch.log(cc)
        return F.cross_entropy(logits + adj, y)

    if loss_name == "logit_adjusted":
        priors = cc / cc.sum()
        adj = float(tau) * torch.log(priors.clamp(min=1e-12))
        return F.cross_entropy(logits + adj, y)

    raise ValueError(f"Unknown loss: {loss_name}")


def read_label_map(label_path: str) -> dict:
    label_map = {"positive": 0, "neutral": 1, "negative": 2}
    id2label = {}
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            sid, lbl = parts[0].strip(), parts[1].strip().lower()
            if lbl not in label_map:
                continue
            id2label[str(sid)] = label_map[lbl]
    return id2label


def find_existing_file(base_dir: str, split: str, subdir: str, sid: str, exts: List[str]) -> Optional[str]:
    for ext in exts:
        p = os.path.join(base_dir, split, subdir, sid + ext)
        if os.path.exists(p):
            return p
    return None


@dataclass
class Sample:
    sid: str
    text_path: str
    image_path: str
    label: int


class MVSASingleDataset(Dataset):
    def __init__(
        self,
        base_dir: str,
        split: str,
        splits_json_path: str,
        id2label: dict,
        baseline_mode: str = "fusion",
        data_layout: str = "split_folders",
        skip_missing: bool = True,
    ):
        self.base_dir = base_dir
        self.split = split
        self.baseline_mode = str(baseline_mode)
        self.data_layout = str(data_layout)
        self.samples: List[Sample] = []

        with open(splits_json_path, "r", encoding="utf-8") as f:
            splits = json.load(f)

        ids = [str(x) for x in splits.get(split, [])]

        missing_label = 0
        missing_text = 0
        missing_image = 0

        need_text = self.baseline_mode != "image"
        need_image = self.baseline_mode != "text"

        split_candidates = ["train", "val", "test"]

        def _find_file_any_split(subdir: str, sid_: str, exts: List[str]) -> Optional[str]:
            for sp in split_candidates:
                p = find_existing_file(base_dir, sp, subdir, sid_, exts)
                if p is not None:
                    return p
            return None

        for sid in ids:
            if sid not in id2label:
                missing_label += 1
                if skip_missing:
                    continue
                raise ValueError(f"Missing label for id={sid}")

            if need_text:
                if self.data_layout == "any_split":
                    text_path = _find_file_any_split("text", sid, [".txt"])
                else:
                    text_path = find_existing_file(base_dir, split, "text", sid, [".txt"])
                if text_path is None:
                    missing_text += 1
                    if skip_missing:
                        continue
                    raise FileNotFoundError(f"Missing text for id={sid} in split={split}")
            else:
                text_path = ""

            if need_image:
                if self.data_layout == "any_split":
                    image_path = _find_file_any_split("images", sid, [".jpg", ".png", ".jpeg"])
                else:
                    image_path = find_existing_file(base_dir, split, "images", sid, [".jpg", ".png", ".jpeg"])
                if image_path is None:
                    missing_image += 1
                    if skip_missing:
                        continue
                    raise FileNotFoundError(f"Missing image for id={sid} in split={split}")
            else:
                image_path = ""

            self.samples.append(Sample(sid=sid, text_path=text_path, image_path=image_path, label=id2label[sid]))

        self.stats = {
            "requested": len(ids),
            "kept": len(self.samples),
            "missing_label": missing_label,
            "missing_text": missing_text,
            "missing_image": missing_image,
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]


class RobertaClipGatedFusionClassifier(nn.Module):
    """Gated Fusion: learns dynamic weights for text and image features"""
    def __init__(
        self,
        roberta_name: str = "roberta-base",
        clip_name: str = "openai/clip-vit-base-patch32",
        num_classes: int = 3,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        baseline_mode: str = "fusion",
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.text_encoder = AutoModel.from_pretrained(
            roberta_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.image_encoder = CLIPModel.from_pretrained(
            clip_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        self.baseline_mode = str(baseline_mode)
        text_dim = int(self.text_encoder.config.hidden_size)
        img_dim = int(self.image_encoder.config.projection_dim)
        
        if self.baseline_mode == "fusion":
            self.text_proj = nn.Linear(text_dim, mlp_hidden)
            self.image_proj = nn.Linear(img_dim, mlp_hidden)
            self.gate = nn.Sequential(
                nn.Linear(mlp_hidden * 2, mlp_hidden),
                nn.Sigmoid()
            )
            in_dim = mlp_hidden
        elif self.baseline_mode == "text":
            in_dim = text_dim
        elif self.baseline_mode == "image":
            in_dim = img_dim
        else:
            raise ValueError(f"Unknown baseline_mode: {self.baseline_mode}")

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def freeze_encoders(self) -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False

    def unfreeze_text_last_n_layers(self, n: int) -> None:
        if n <= 0:
            return
        enc = getattr(self.text_encoder, "encoder", None)
        layers = getattr(enc, "layer", None) if enc is not None else None
        if layers is None:
            raise RuntimeError(
                "Text encoder does not expose encoder.layer; cannot unfreeze last N layers for this model. "
                "Try --no_freeze_encoders to finetune all parameters."
            )
        if not hasattr(layers, "__len__"):
            raise RuntimeError("Unexpected encoder.layer type; cannot determine number of layers.")
        total = len(layers)
        n = min(int(n), int(total))
        for layer in layers[total - n :]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.baseline_mode == "text":
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            feat = text_feat
        elif self.baseline_mode == "image":
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            feat = img_feat
        else:
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            
            text_proj = torch.relu(self.text_proj(text_feat))
            img_proj = torch.relu(self.image_proj(img_feat))
            
            gate_input = torch.cat([text_proj, img_proj], dim=-1)
            gate_weight = self.gate(gate_input)
            
            feat = gate_weight * text_proj + (1 - gate_weight) * img_proj
        
        logits = self.classifier(feat)
        return logits


class RobertaClipCrossAttentionClassifier(nn.Module):
    """Cross-Attention Fusion: text and image attend to each other"""
    def __init__(
        self,
        roberta_name: str = "roberta-base",
        clip_name: str = "openai/clip-vit-base-patch32",
        num_classes: int = 3,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        baseline_mode: str = "fusion",
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.text_encoder = AutoModel.from_pretrained(
            roberta_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.image_encoder = CLIPModel.from_pretrained(
            clip_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        self.baseline_mode = str(baseline_mode)
        text_dim = int(self.text_encoder.config.hidden_size)
        img_dim = int(self.image_encoder.config.projection_dim)
        
        if self.baseline_mode == "fusion":
            self.text_proj = nn.Linear(text_dim, mlp_hidden)
            self.image_proj = nn.Linear(img_dim, mlp_hidden)
            
            self.text_to_image_attn = nn.MultiheadAttention(mlp_hidden, num_heads=4, dropout=dropout, batch_first=True)
            self.image_to_text_attn = nn.MultiheadAttention(mlp_hidden, num_heads=4, dropout=dropout, batch_first=True)
            
            self.layer_norm1 = nn.LayerNorm(mlp_hidden)
            self.layer_norm2 = nn.LayerNorm(mlp_hidden)
            
            in_dim = mlp_hidden * 2
        elif self.baseline_mode == "text":
            in_dim = text_dim
        elif self.baseline_mode == "image":
            in_dim = img_dim
        else:
            raise ValueError(f"Unknown baseline_mode: {self.baseline_mode}")

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def freeze_encoders(self) -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False

    def unfreeze_text_last_n_layers(self, n: int) -> None:
        if n <= 0:
            return
        enc = getattr(self.text_encoder, "encoder", None)
        layers = getattr(enc, "layer", None) if enc is not None else None
        if layers is None:
            raise RuntimeError(
                "Text encoder does not expose encoder.layer; cannot unfreeze last N layers for this model. "
                "Try --no_freeze_encoders to finetune all parameters."
            )
        if not hasattr(layers, "__len__"):
            raise RuntimeError("Unexpected encoder.layer type; cannot determine number of layers.")
        total = len(layers)
        n = min(int(n), int(total))
        for layer in layers[total - n :]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.baseline_mode == "text":
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            feat = text_feat
        elif self.baseline_mode == "image":
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            feat = img_feat
        else:
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            
            text_proj = torch.relu(self.text_proj(text_feat)).unsqueeze(1)
            img_proj = torch.relu(self.image_proj(img_feat)).unsqueeze(1)
            
            text_attended, _ = self.text_to_image_attn(text_proj, img_proj, img_proj)
            text_attended = self.layer_norm1(text_attended.squeeze(1) + text_proj.squeeze(1))
            
            img_attended, _ = self.image_to_text_attn(img_proj, text_proj, text_proj)
            img_attended = self.layer_norm2(img_attended.squeeze(1) + img_proj.squeeze(1))
            
            feat = torch.cat([text_attended, img_attended], dim=-1)
        
        logits = self.classifier(feat)
        return logits


class RobertaClipMultiGranularityClassifier(nn.Module):
    """
    Multi-Granularity Feature Fusion (MGGF).

    For each modality we extract TWO representations:
      global = CLS token   (coarse, sentence/image-level)
      local  = mean-pooled token / patch sequence  (fine-grained)

    Then:
      X = MLP( concat(text_global, text_local, image_global, image_local) )
    """

    def __init__(
        self,
        roberta_name: str = "roberta-base",
        clip_name: str = "openai/clip-vit-base-patch32",
        num_classes: int = 3,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        baseline_mode: str = "fusion",
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.text_encoder = AutoModel.from_pretrained(
            roberta_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.image_encoder = CLIPModel.from_pretrained(
            clip_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        self.baseline_mode = str(baseline_mode)
        text_dim = int(self.text_encoder.config.hidden_size)          # 768 for deberta-v3-base
        img_vision_dim = int(self.image_encoder.config.vision_config.hidden_size)  # 768 for clip-vit-base
        img_proj_dim = int(self.image_encoder.config.projection_dim)  # 512

        if self.baseline_mode == "fusion":
            # Project each granularity to mlp_hidden
            self.text_global_proj = nn.Linear(text_dim, mlp_hidden)
            self.text_local_proj = nn.Linear(text_dim, mlp_hidden)
            self.image_global_proj = nn.Linear(img_vision_dim, mlp_hidden)
            self.image_local_proj = nn.Linear(img_vision_dim, mlp_hidden)
            in_dim = mlp_hidden * 4
        elif self.baseline_mode == "text":
            in_dim = text_dim
        elif self.baseline_mode == "image":
            in_dim = img_proj_dim
        else:
            raise ValueError(f"Unknown baseline_mode: {self.baseline_mode}")

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def freeze_encoders(self) -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False

    def unfreeze_text_last_n_layers(self, n: int) -> None:
        if n <= 0:
            return
        enc = getattr(self.text_encoder, "encoder", None)
        layers = getattr(enc, "layer", None) if enc is not None else None
        if layers is None:
            raise RuntimeError(
                "Text encoder does not expose encoder.layer; cannot unfreeze last N layers."
            )
        if not hasattr(layers, "__len__"):
            raise RuntimeError("Unexpected encoder.layer type.")
        total = len(layers)
        n = min(int(n), int(total))
        for layer in layers[total - n :]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        if self.baseline_mode == "text":
            text_out = self.text_encoder(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=True
            )
            feat = text_out.last_hidden_state[:, 0, :]
        elif self.baseline_mode == "image":
            feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
        else:
            # ---- text: global + local ----
            text_out = self.text_encoder(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=True
            )
            text_hidden = text_out.last_hidden_state          # [B, seq_len, text_dim]
            text_global = text_hidden[:, 0, :]                # CLS token

            # masked mean-pool over real tokens (skip CLS at index 0)
            token_mask = attention_mask[:, 1:].unsqueeze(-1).float()   # [B, seq_len-1, 1]
            text_local = (text_hidden[:, 1:, :] * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp(min=1e-9)

            # ---- image: global + local ----
            vision_out = self.image_encoder.vision_model(pixel_values=pixel_values)
            img_hidden = vision_out.last_hidden_state         # [B, num_patches+1, vision_dim]
            image_global = img_hidden[:, 0, :]                # CLS token
            image_local = img_hidden[:, 1:, :].mean(dim=1)    # mean over patches

            # ---- project each granularity ----
            tg = torch.relu(self.text_global_proj(text_global))
            tl = torch.relu(self.text_local_proj(text_local))
            ig = torch.relu(self.image_global_proj(image_global))
            il = torch.relu(self.image_local_proj(image_local))

            feat = torch.cat([tg, tl, ig, il], dim=-1)       # [B, 4*mlp_hidden]

        logits = self.classifier(feat)
        return logits


class RobertaClipConcatClassifier(nn.Module):
    def __init__(
        self,
        roberta_name: str = "roberta-base",
        clip_name: str = "openai/clip-vit-base-patch32",
        num_classes: int = 3,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        baseline_mode: str = "fusion",
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.text_encoder = AutoModel.from_pretrained(
            roberta_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.image_encoder = CLIPModel.from_pretrained(
            clip_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        self.baseline_mode = str(baseline_mode)
        text_dim = int(self.text_encoder.config.hidden_size)
        img_dim = int(self.image_encoder.config.projection_dim)
        if self.baseline_mode == "text":
            in_dim = text_dim
        elif self.baseline_mode == "image":
            in_dim = img_dim
        elif self.baseline_mode == "fusion":
            in_dim = text_dim + img_dim
        else:
            raise ValueError(f"Unknown baseline_mode: {self.baseline_mode}")

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def freeze_encoders(self) -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False

    def unfreeze_text_last_n_layers(self, n: int) -> None:
        if n <= 0:
            return

        enc = getattr(self.text_encoder, "encoder", None)
        layers = getattr(enc, "layer", None) if enc is not None else None
        if layers is None:
            raise RuntimeError(
                "Text encoder does not expose encoder.layer; cannot unfreeze last N layers for this model. "
                "Try --no_freeze_encoders to finetune all parameters."
            )

        if not hasattr(layers, "__len__"):
            raise RuntimeError("Unexpected encoder.layer type; cannot determine number of layers.")

        total = len(layers)
        n = min(int(n), int(total))
        for layer in layers[total - n :]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.baseline_mode == "text":
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            feat = text_feat
        elif self.baseline_mode == "image":
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            feat = img_feat
        else:
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            feat = torch.cat([text_feat, img_feat], dim=-1)
        logits = self.classifier(feat)
        return logits


def build_collate_fn(tokenizer, clip_processor, max_length: int, on_bad_image: str, baseline_mode: str):
    warn_state = {"printed": 0}
    baseline_mode = str(baseline_mode)

    def collate(samples: List[Sample]) -> Tuple[dict, torch.Tensor]:
        texts = []
        images = []
        labels = []
        bad_images = 0
        bad_examples: List[str] = []
        for s in samples:
            if baseline_mode == "image":
                texts.append("empty")
            else:
                with open(s.text_path, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read().strip()
                texts.append(txt if txt else "empty")

            if baseline_mode == "text":
                images.append(Image.new("RGB", (224, 224), (0, 0, 0)))
            else:
                try:
                    with Image.open(s.image_path) as img:
                        images.append(img.convert("RGB"))
                except Exception:
                    if on_bad_image == "raise":
                        raise
                    bad_images += 1
                    if len(bad_examples) < 5:
                        bad_examples.append(f"{s.sid}:{os.path.basename(s.image_path)}")
                    images.append(Image.new("RGB", (224, 224), (0, 0, 0)))

            labels.append(s.label)

        if bad_images > 0 and warn_state["printed"] < 10:
            print(
                f"Warning: {bad_images}/{len(samples)} unreadable images in batch; "
                f"using blank fallback. examples={bad_examples}",
                file=sys.stderr,
            )
            warn_state["printed"] += 1

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        img_inputs = clip_processor(images=images, return_tensors="pt")

        batch = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "pixel_values": img_inputs["pixel_values"],
        }
        y = torch.tensor(labels, dtype=torch.long)
        return batch, y

    return collate


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, show_progress: bool = False, desc: str = "") -> dict:
    model.eval()
    all_preds = []
    all_labels = []

    iterator = loader
    pbar = None
    if show_progress:
        try:
            from tqdm import tqdm  # type: ignore

            pbar = tqdm(total=len(loader), desc=desc if desc else "eval", unit="batch")
        except Exception:
            pbar = None

    for i, (batch, y) in enumerate(iterator):
        for k in batch:
            batch[k] = batch[k].to(device)
        y = y.to(device)

        logits = model(**batch)
        preds = logits.argmax(dim=-1)

        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())

        if pbar is not None:
            pbar.update(1)
        elif show_progress and (i == 0 or (i + 1) % 50 == 0 or (i + 1) == len(loader)):
            print(f"{desc if desc else 'eval'}: {i+1}/{len(loader)}", file=sys.stderr)

    if pbar is not None:
        pbar.close()

    y_true = np.concatenate(all_labels, axis=0) if all_labels else np.array([])
    y_pred = np.concatenate(all_preds, axis=0) if all_preds else np.array([])

    if y_true.size == 0:
        return {"acc": 0.0, "macro_f1": 0.0, "report": "", "cm": None}

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = classification_report(y_true, y_pred, target_names=["positive", "neutral", "negative"], zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {"acc": acc, "macro_f1": macro_f1, "report": report, "cm": cm}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits.json"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--data_layout", type=str, default="split_folders", choices=["split_folders", "any_split"])

    parser.add_argument("--roberta", type=str, default="roberta-base")
    parser.add_argument("--clip", type=str, default="openai/clip-vit-base-patch32")

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--mlp_hidden", type=int, default=256)

    parser.add_argument("--baseline_mode", type=str, default="fusion", choices=["text", "image", "fusion"])
    parser.add_argument("--fusion_strategy", type=str, default="concat", choices=["concat", "gated", "cross_attention", "multi_granularity"], help="Fusion strategy for multimodal baseline")
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "balanced_softmax", "logit_adjusted"])
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--weighted_sampler", action="store_true")

    parser.add_argument("--freeze_encoders", action="store_true")
    parser.add_argument("--no_freeze_encoders", action="store_true")
    parser.add_argument("--unfreeze_text_layers", type=int, default=0)
    parser.add_argument("--on_bad_image", type=str, default="blank", choices=["blank", "raise"])
    parser.add_argument("--skip_missing", action="store_true")
    parser.add_argument("--no_skip_missing", action="store_true")

    parser.add_argument("--select_metric", type=str, default="macro_f1", choices=["macro_f1", "acc"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--save_name", type=str, default="roberta_clip_baseline_best.pth")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--hf_mirror", action="store_true")
    parser.add_argument("--hf_endpoint", type=str, default="")
    parser.add_argument("--cache_dir", type=str, default="")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint if available")

    args = parser.parse_args()

    seeds_list: List[int] = []
    if isinstance(args.seeds, str) and args.seeds.strip():
        parts = [p.strip() for p in args.seeds.split(",") if p.strip()]
        for p in parts:
            seeds_list.append(int(p))
    else:
        seeds_list.append(int(args.seed))

    hf_endpoint = args.hf_endpoint.strip() if isinstance(args.hf_endpoint, str) else ""
    _configure_hf_endpoint(hf_endpoint if hf_endpoint else None, args.hf_mirror)

    cache_dir = args.cache_dir.strip() if isinstance(args.cache_dir, str) else ""
    cache_dir = cache_dir if cache_dir else None

    from transformers import AutoTokenizer, CLIPProcessor

    base_dir = os.path.abspath(args.data_dir)
    splits_json = os.path.abspath(args.splits_json)
    label_path = os.path.abspath(args.label_path)

    if args.no_freeze_encoders:
        freeze_encoders = False
    elif args.freeze_encoders:
        freeze_encoders = True
    else:
        freeze_encoders = True

    if args.no_skip_missing:
        skip_missing = False
    elif args.skip_missing:
        skip_missing = True
    else:
        skip_missing = True

    def run_one_seed(seed: int) -> dict:
        set_seed(int(seed))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {device}")
        
        # Select model class based on fusion strategy
        if str(args.baseline_mode) == "fusion":
            fusion_strategy = str(args.fusion_strategy)
            if fusion_strategy == "gated":
                ModelClass = RobertaClipGatedFusionClassifier
                print(f"Using Gated Fusion strategy")
            elif fusion_strategy == "cross_attention":
                ModelClass = RobertaClipCrossAttentionClassifier
                print(f"Using Cross-Attention Fusion strategy")
            elif fusion_strategy == "multi_granularity":
                ModelClass = RobertaClipMultiGranularityClassifier
                print(f"Using Multi-Granularity Feature Fusion strategy")
            else:
                ModelClass = RobertaClipConcatClassifier
                print(f"Using Concat Fusion strategy")
        else:
            ModelClass = RobertaClipConcatClassifier

        id2label = read_label_map(label_path)

        train_ds = MVSASingleDataset(
            base_dir,
            "train",
            splits_json,
            id2label,
            baseline_mode=str(args.baseline_mode),
            data_layout=str(args.data_layout),
            skip_missing=skip_missing,
        )
        val_ds = MVSASingleDataset(
            base_dir,
            "val",
            splits_json,
            id2label,
            baseline_mode=str(args.baseline_mode),
            data_layout=str(args.data_layout),
            skip_missing=skip_missing,
        )
        test_ds = MVSASingleDataset(
            base_dir,
            "test",
            splits_json,
            id2label,
            baseline_mode=str(args.baseline_mode),
            data_layout=str(args.data_layout),
            skip_missing=skip_missing,
        )

        print(f"Train stats: {train_ds.stats}")
        print(f"Val stats:   {val_ds.stats}")
        print(f"Test stats:  {test_ds.stats}")

        if args.use_slow_tokenizer:
            from transformers import DebertaV2Tokenizer
            tokenizer = DebertaV2Tokenizer.from_pretrained(
                args.roberta,
                cache_dir=cache_dir,
                local_files_only=args.local_files_only,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                args.roberta,
                use_fast=True,
                cache_dir=cache_dir,
                local_files_only=args.local_files_only,
            )
        clip_processor = CLIPProcessor.from_pretrained(
            args.clip,
            cache_dir=cache_dir,
            local_files_only=args.local_files_only,
        )

        collate_fn = build_collate_fn(
            tokenizer,
            clip_processor,
            args.max_length,
            on_bad_image=str(args.on_bad_image),
            baseline_mode=str(args.baseline_mode),
        )

        train_labels = _get_train_labels(train_ds)
        class_counts = _get_class_counts(train_labels, num_classes=3)

        if str(args.loss) != "ce":
            priors = (class_counts / class_counts.sum().clamp(min=1.0)).tolist()
            print(f"Class counts (train): {class_counts.tolist()}")
            print(f"Class priors (train): {priors}")
            if args.weighted_sampler:
                print(
                    f"Warning: --weighted_sampler with --loss {str(args.loss)} can over-correct class imbalance and hurt acc/macro_f1. "
                    f"Try either (1) --weighted_sampler + --loss ce, or (2) no sampler + --loss {str(args.loss)}.",
                    file=sys.stderr,
                )

        if args.weighted_sampler:
            sampler = _build_weighted_sampler(train_labels, num_classes=3)
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=False, num_workers=0, collate_fn=collate_fn)
        else:
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)

        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

        model = ModelClass(
            roberta_name=args.roberta,
            clip_name=args.clip,
            num_classes=3,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            baseline_mode=str(args.baseline_mode),
            cache_dir=cache_dir,
            local_files_only=args.local_files_only,
        )

        if freeze_encoders:
            model.freeze_encoders()
            if int(args.unfreeze_text_layers) > 0:
                model.unfreeze_text_last_n_layers(int(args.unfreeze_text_layers))

        model.to(device)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        print(f"Trainable params: {sum(p.numel() for p in trainable_params)}")

        optimizer = optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=args.weight_decay)

        best_val_score = -1.0
        epochs_no_improve = 0
        start_epoch = 1
        os.makedirs(args.save_dir, exist_ok=True)
        save_name = _auto_save_name(args.save_name, seed=int(seed)) if len(seeds_list) > 1 else str(args.save_name)
        save_path = os.path.join(args.save_dir, save_name)
        ckpt_path = save_path.replace(".pth", "_resume.pth")

        # --- resume from checkpoint ---
        if args.resume and os.path.exists(ckpt_path):
            print(f"[Resume] Loading checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_score = float(ckpt["best_val_score"])
            epochs_no_improve = int(ckpt["epochs_no_improve"])
            print(f"[Resume] Resuming from epoch {start_epoch}, best_val_score={best_val_score:.4f}")

        for epoch in range(start_epoch, int(args.epochs) + 1):
            model.train()
            losses = []

            train_iter = train_loader
            train_pbar = None
            if args.progress:
                try:
                    from tqdm import tqdm  # type: ignore

                    train_pbar = tqdm(total=len(train_loader), desc=f"train epoch {epoch}", unit="batch")
                except Exception:
                    train_pbar = None

            for i, (batch, y) in enumerate(train_iter):
                for k in batch:
                    batch[k] = batch[k].to(device)
                y = y.to(device)

                logits = model(**batch)
                loss = _compute_loss(
                    logits,
                    y,
                    loss_name=str(args.loss),
                    class_counts=class_counts,
                    tau=float(args.tau),
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                losses.append(float(loss.detach().cpu().item()))

                if train_pbar is not None:
                    train_pbar.update(1)
                elif args.progress and (i == 0 or (i + 1) % 50 == 0 or (i + 1) == len(train_loader)):
                    print(f"train epoch {epoch}: {i+1}/{len(train_loader)}", file=sys.stderr)

            if train_pbar is not None:
                train_pbar.close()

            train_loss = float(np.mean(losses)) if losses else 0.0

            val_metrics = evaluate(model, val_loader, device, show_progress=args.progress, desc=f"val epoch {epoch}")
            print(
                f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                f"val_acc {val_metrics['acc']:.4f} | val_macro_f1 {val_metrics['macro_f1']:.4f}"
            )

            if str(args.select_metric) == "acc":
                cur_score = float(val_metrics["acc"])
            else:
                cur_score = float(val_metrics["macro_f1"])

            if cur_score > best_val_score:
                best_val_score = cur_score
                epochs_no_improve = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "seed": int(seed),
                    "val_acc": val_metrics["acc"],
                    "val_macro_f1": val_metrics["macro_f1"],
                }, save_path)
                print(f"Saved best model to: {save_path}")
            else:
                epochs_no_improve += 1
                if int(args.patience) > 0 and epochs_no_improve >= int(args.patience):
                    print(f"Early stopping: no improvement for {epochs_no_improve} epoch(s).")
                    break

            # --- save resume checkpoint every epoch ---
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_score": best_val_score,
                "epochs_no_improve": epochs_no_improve,
                "seed": int(seed),
            }, ckpt_path)
            print(f"Resume checkpoint saved: {ckpt_path} (epoch {epoch})")

        if str(args.select_metric) == "acc":
            print(f"Best val_acc: {best_val_score:.4f}")
        else:
            print(f"Best val_macro_f1: {best_val_score:.4f}")

        # --- clean up resume checkpoint after seed finishes ---
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
            print(f"Removed resume checkpoint: {ckpt_path}")

        if os.path.exists(save_path):
            ckpt = torch.load(save_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])

        test_metrics = evaluate(model, test_loader, device, show_progress=args.progress, desc="test")
        print("=== Test Evaluation (best val model) ===")
        print(f"Test acc:      {test_metrics['acc']:.4f}")
        print(f"Test macro_f1: {test_metrics['macro_f1']:.4f}")
        print("Confusion matrix:")
        print(test_metrics["cm"])
        print("Classification report:")
        print(test_metrics["report"])

        return {
            "seed": int(seed),
            "best_val_score": float(best_val_score),
            "test_acc": float(test_metrics["acc"]),
            "test_macro_f1": float(test_metrics["macro_f1"]),
        }

    all_runs: List[dict] = []
    for s in seeds_list:
        print(f"\n=== Run seed={int(s)} ===")
        # --- skip seeds that already have a finished model (when --resume) ---
        if args.resume:
            done_name = _auto_save_name(args.save_name, seed=int(s)) if len(seeds_list) > 1 else str(args.save_name)
            done_path = os.path.join(args.save_dir, done_name)
            resume_path = done_path.replace(".pth", "_resume.pth")
            if os.path.exists(done_path) and not os.path.exists(resume_path):
                print(f"[Resume] Seed {s} already finished ({done_path} exists), skipping.")
                ckpt = torch.load(done_path, map_location="cpu")
                all_runs.append({
                    "seed": int(s),
                    "best_val_score": float(ckpt.get("val_macro_f1", ckpt.get("val_acc", 0.0))),
                    "test_acc": -1.0,
                    "test_macro_f1": -1.0,
                })
                continue
        all_runs.append(run_one_seed(int(s)))

    if len(all_runs) > 1:
        accs = np.array([r["test_acc"] for r in all_runs], dtype=np.float64)
        f1s = np.array([r["test_macro_f1"] for r in all_runs], dtype=np.float64)
        print("\n=== Summary over seeds ===")
        print(f"Seeds: {', '.join(str(r['seed']) for r in all_runs)}")
        print(f"Test acc:      mean={accs.mean():.4f} std={accs.std(ddof=1):.4f}")
        print(f"Test macro_f1: mean={f1s.mean():.4f} std={f1s.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
