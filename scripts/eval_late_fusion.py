#!/usr/bin/env python3
"""
Late Fusion Evaluation Script
Loads separately trained text-only and image-only models,
averages their logits on the test set, and reports metrics.
"""
import os
import sys
import json
import argparse
from typing import List, Tuple
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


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


def find_existing_file(base_path: str, extensions: List[str]) -> str:
    for ext in extensions:
        candidate = f"{base_path}.{ext}"
        if os.path.isfile(candidate):
            return candidate
    return ""


class Sample:
    def __init__(self, sid: str, text_path: str, image_path: str, label: int):
        self.sid = sid
        self.text_path = text_path
        self.image_path = image_path
        self.label = label


class MVSASingleDataset:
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
        ids = splits.get(split, [])

        need_text = self.baseline_mode != "image"
        need_image = self.baseline_mode != "text"

        stats = {
            "requested": len(ids),
            "kept": 0,
            "missing_label": 0,
            "missing_text": 0,
            "missing_image": 0,
        }

        for sid in ids:
            sid = str(sid)
            if sid not in id2label:
                stats["missing_label"] += 1
                if not skip_missing:
                    raise ValueError(f"No label for sample {sid}")
                continue

            if self.data_layout == "split_folders":
                text_base = os.path.join(self.base_dir, split, "text", sid)
                image_base = os.path.join(self.base_dir, split, "images", sid)
            else:
                text_base = os.path.join(self.base_dir, "data", sid)
                image_base = os.path.join(self.base_dir, "data", sid)

            if need_text:
                text_path = find_existing_file(text_base, ["txt"])
                if not text_path:
                    stats["missing_text"] += 1
                    if not skip_missing:
                        raise FileNotFoundError(f"Text not found for {sid}")
                    continue
            else:
                text_path = ""

            if need_image:
                image_path = find_existing_file(image_base, ["jpg", "png", "jpeg"])
                if not image_path:
                    stats["missing_image"] += 1
                    if not skip_missing:
                        raise FileNotFoundError(f"Image not found for {sid}")
                    continue
            else:
                image_path = ""

            self.samples.append(Sample(sid, text_path, image_path, id2label[sid]))
            stats["kept"] += 1

        print(f"{split.capitalize()} stats: {stats}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def build_collate_fn(tokenizer, clip_processor, max_length: int, on_bad_image: str, baseline_mode: str):
    warn_state = {"printed": 0}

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
                    bad_examples.append(s.sid)
                    images.append(Image.new("RGB", (224, 224), (0, 0, 0)))

            labels.append(s.label)

        if bad_images > 0 and warn_state["printed"] < 3:
            print(
                f"Warning: {bad_images} bad images in batch (e.g., {bad_examples[:3]}). Using blank placeholder.",
                file=sys.stderr,
            )
            warn_state["printed"] += 1

        text_enc = tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        img_enc = clip_processor(images=images, return_tensors="pt")
        labels_t = torch.tensor(labels, dtype=torch.long)

        return {
            "input_ids": text_enc["input_ids"],
            "attention_mask": text_enc["attention_mask"],
            "pixel_values": img_enc["pixel_values"],
        }, labels_t

    return collate


class RobertaClipConcatClassifier(nn.Module):
    def __init__(
        self,
        roberta_name: str,
        clip_name: str,
        num_classes: int,
        mlp_hidden: int,
        dropout: float,
        baseline_mode: str,
        cache_dir: str = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.baseline_mode = str(baseline_mode)

        if self.baseline_mode != "image":
            self.text_encoder = AutoModel.from_pretrained(
                roberta_name,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
            text_dim = self.text_encoder.config.hidden_size
        else:
            self.text_encoder = None
            text_dim = 0

        if self.baseline_mode != "text":
            self.image_encoder = CLIPModel.from_pretrained(
                clip_name,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
            img_dim = self.image_encoder.config.projection_dim
        else:
            self.image_encoder = None
            img_dim = 0

        if self.baseline_mode == "text":
            feat_dim = text_dim
        elif self.baseline_mode == "image":
            feat_dim = img_dim
        else:
            feat_dim = text_dim + img_dim

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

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


def load_model(
    checkpoint_path: str,
    baseline_mode: str,
    roberta_name: str,
    clip_name: str,
    num_classes: int,
    mlp_hidden: int,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    device: torch.device,
) -> nn.Module:
    model = RobertaClipConcatClassifier(
        roberta_name=roberta_name,
        clip_name=clip_name,
        num_classes=num_classes,
        mlp_hidden=mlp_hidden,
        dropout=dropout,
        baseline_mode=baseline_mode,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    state = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if isinstance(state, dict) and "model_state_dict" in state:
        state_dict = state["model_state_dict"]
    else:
        state_dict = state
    
    # Use strict=False to allow loading models with extra keys
    # (e.g., image-only models may have full CLIP including text_model)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def evaluate_late_fusion(
    text_model: nn.Module,
    image_model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    fusion_weight: float = 0.5,
) -> Tuple[float, float, np.ndarray, str]:
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch, labels in tqdm(dataloader, desc="test", unit="batch"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            labels = labels.to(device)

            text_logits = text_model(input_ids, attention_mask, pixel_values)
            image_logits = image_model(input_ids, attention_mask, pixel_values)

            fused_logits = fusion_weight * text_logits + (1 - fusion_weight) * image_logits
            preds = torch.argmax(fused_logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels,
        all_preds,
        target_names=["positive", "neutral", "negative"],
        digits=2,
    )

    return acc, macro_f1, cm, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_strat_seed42.json"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--data_layout", type=str, default="any_split", choices=["split_folders", "any_split"])

    parser.add_argument("--text_model_pattern", type=str, default="models/phase0_text_deberta_tau05_seed{seed}.pth")
    parser.add_argument("--image_model_pattern", type=str, default="models/phase0_image_clip_tau05_seed{seed}.pth")

    parser.add_argument("--roberta", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--clip", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--mlp_hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--fusion_weight", type=float, default=0.5, help="Weight for text logits (1-weight for image)")

    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    parser.add_argument("--on_bad_image", type=str, default="blank", choices=["blank", "raise"])

    args = parser.parse_args()

    if "HF_ENDPOINT" in os.environ:
        print(f"Using HF_ENDPOINT: {os.environ['HF_ENDPOINT']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    id2label = read_label_map(args.label_path)

    from transformers import AutoTokenizer, CLIPProcessor
    tokenizer = AutoTokenizer.from_pretrained(
        args.roberta,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        use_fast=not args.use_slow_tokenizer,
    )
    clip_processor = CLIPProcessor.from_pretrained(
        args.clip,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )

    seeds_list = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    test_accs = []
    test_f1s = []

    for seed in seeds_list:
        print(f"\n{'='*60}")
        print(f"Evaluating seed {seed}")
        print(f"{'='*60}")

        text_model_path = str(args.text_model_pattern).replace("{seed}", str(seed))
        image_model_path = str(args.image_model_pattern).replace("{seed}", str(seed))

        if not os.path.exists(text_model_path):
            print(f"Warning: Text model not found: {text_model_path}, skipping seed {seed}")
            continue
        if not os.path.exists(image_model_path):
            print(f"Warning: Image model not found: {image_model_path}, skipping seed {seed}")
            continue

        text_model = load_model(
            text_model_path,
            baseline_mode="text",
            roberta_name=args.roberta,
            clip_name=args.clip,
            num_classes=3,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            device=device,
        )

        image_model = load_model(
            image_model_path,
            baseline_mode="image",
            roberta_name=args.roberta,
            clip_name=args.clip,
            num_classes=3,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            device=device,
        )

        test_dataset = MVSASingleDataset(
            args.data_dir,
            "test",
            args.splits_json,
            id2label,
            baseline_mode="fusion",
            data_layout=args.data_layout,
            skip_missing=True,
        )

        collate_fn = build_collate_fn(
            tokenizer,
            clip_processor,
            args.max_length,
            on_bad_image=args.on_bad_image,
            baseline_mode="fusion",
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        acc, macro_f1, cm, report = evaluate_late_fusion(
            text_model,
            image_model,
            test_loader,
            device,
            fusion_weight=args.fusion_weight,
        )

        print(f"\n=== Test Evaluation (Late Fusion, seed {seed}) ===")
        print(f"Test acc:      {acc:.4f}")
        print(f"Test macro_f1: {macro_f1:.4f}")
        print(f"Confusion matrix:\n{cm}")
        print(f"Classification report:\n{report}")

        test_accs.append(acc)
        test_f1s.append(macro_f1)

    if len(test_accs) > 1:
        print(f"\n{'='*60}")
        print(f"=== Summary over seeds ===")
        print(f"{'='*60}")
        print(f"Seeds: {', '.join(map(str, seeds_list[:len(test_accs)]))}")
        print(f"Test acc:      mean={np.mean(test_accs):.4f} std={np.std(test_accs):.4f}")
        print(f"Test macro_f1: mean={np.mean(test_f1s):.4f} std={np.std(test_f1s):.4f}")


if __name__ == "__main__":
    main()
