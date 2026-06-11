import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from manifest_text_dataset import ManifestTextDataset, TextStandardizeConfig, build_text_collate_fn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEMEVAL_MANIFEST = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"
DEFAULT_TOMBERT_TWITTER_DIR = PROJECT_ROOT / "data" / "processed" / "tombert_absa" / "twitter"
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "hf_cache"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


class _Out:
    def __init__(self, loss: Optional[torch.Tensor], logits: torch.Tensor):
        self.loss = loss
        self.logits = logits


class FGM:
    """Fast Gradient Method 对抗训练：对 word-embedding 层施加 L2 归一化扰动"""

    def __init__(self, model: nn.Module, eps: float = 1.0, emb_name: str = "word_embeddings"):
        self.model = model
        self.eps = float(eps)
        self.emb_name = emb_name
        self.backup: Dict[str, torch.Tensor] = {}

    def attack(self) -> None:
        for name, p in self.model.named_parameters():
            if p.requires_grad and self.emb_name in name:
                if p.grad is None:
                    continue
                self.backup[name] = p.data.clone()
                norm = torch.norm(p.grad)
                if float(norm) != 0.0 and not torch.isnan(norm):
                    r_at = self.eps * p.grad / norm
                    p.data.add_(r_at)

    def restore(self) -> None:
        for name, p in self.model.named_parameters():
            if name in self.backup:
                p.data = self.backup[name]
        self.backup = {}


def rdrop_kl_loss(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    """对称 KL 散度 (R-Drop)"""
    lp1 = F.log_softmax(logits1, dim=-1)
    lp2 = F.log_softmax(logits2, dim=-1)
    p1 = lp1.exp()
    p2 = lp2.exp()
    kl1 = F.kl_div(lp1, p2, reduction="batchmean")
    kl2 = F.kl_div(lp2, p1, reduction="batchmean")
    return 0.5 * (kl1 + kl2)


class TextAuxFusionClassifier(nn.Module):
    def __init__(
        self,
        text_encoder: nn.Module,
        num_labels: int,
        aux_vocab_size: int,
        aux_pad_id: int,
        aux_emb_dim: int,
        fusion: str,
        aux_source: str,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.text_encoder = text_encoder
        self.aux_source = str(aux_source)
        self.fusion = str(fusion)

        hidden_size = int(getattr(getattr(text_encoder, "config", None), "hidden_size", 768))
        self.aux_emb = nn.Embedding(int(aux_vocab_size), int(aux_emb_dim), padding_idx=int(aux_pad_id))
        self.aux_proj = nn.Linear(int(aux_emb_dim), int(hidden_size))
        self.drop = nn.Dropout(float(dropout))

        if self.fusion == "gate":
            self.gate = nn.Linear(int(hidden_size) * 2, int(hidden_size))
            self.classifier = nn.Linear(int(hidden_size), int(num_labels))
        else:
            self.classifier = nn.Linear(int(hidden_size) * 2, int(num_labels))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        emoji_ids: Optional[torch.Tensor] = None,
        emoji_mask: Optional[torch.Tensor] = None,
        emoticon_ids: Optional[torch.Tensor] = None,
        emoticon_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        enc_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            enc_kwargs["token_type_ids"] = token_type_ids

        out = self.text_encoder(**enc_kwargs)
        pool = getattr(out, "pooler_output", None)
        if pool is None:
            pool = out.last_hidden_state[:, 0]
        text_vec = self.drop(pool)

        if self.aux_source == "emoticon":
            aux_ids = emoticon_ids
            aux_mask = emoticon_mask
        else:
            aux_ids = emoji_ids
            aux_mask = emoji_mask

        if aux_ids is None or aux_mask is None:
            raise RuntimeError("Aux branch enabled but aux_ids/aux_mask missing from batch")

        aux_emb = self.aux_emb(aux_ids)
        m = aux_mask.to(dtype=aux_emb.dtype)
        denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        aux_vec = (aux_emb * m.unsqueeze(-1)).sum(dim=1) / denom
        aux_vec = self.drop(self.aux_proj(aux_vec))

        if self.fusion == "gate":
            g = torch.sigmoid(self.gate(torch.cat([text_vec, aux_vec], dim=-1)))
            fused = g * text_vec + (1.0 - g) * aux_vec
            fused = self.drop(fused)
            logits = self.classifier(fused)
        else:
            fused = torch.cat([text_vec, aux_vec], dim=-1)
            fused = self.drop(fused)
            logits = self.classifier(fused)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return _Out(loss=loss, logits=logits)


class TextImageFusionClassifier(nn.Module):
    def __init__(
        self,
        text_encoder: nn.Module,
        image_encoder: nn.Module,
        num_labels: int,
        fusion: str,
        mm_hidden: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.fusion = str(fusion)

        text_dim = int(getattr(getattr(text_encoder, "config", None), "hidden_size", 768))
        vision_cfg = getattr(getattr(image_encoder, "config", None), "vision_config", None)
        img_dim = int(getattr(vision_cfg, "hidden_size", 768))
        proj_dim = int(getattr(getattr(image_encoder, "config", None), "projection_dim", 512))

        self.drop = nn.Dropout(float(dropout))

        if self.fusion == "cross_attn":
            self.text_proj = nn.Linear(text_dim, int(mm_hidden))
            self.img_proj = nn.Linear(img_dim, int(mm_hidden))

            self.text_to_image_attn = nn.MultiheadAttention(int(mm_hidden), num_heads=int(num_heads), dropout=float(dropout), batch_first=True)
            self.image_to_text_attn = nn.MultiheadAttention(int(mm_hidden), num_heads=int(num_heads), dropout=float(dropout), batch_first=True)

            self.layer_norm_t = nn.LayerNorm(int(mm_hidden))
            self.layer_norm_i = nn.LayerNorm(int(mm_hidden))

            in_dim = int(mm_hidden) * 2
        elif self.fusion == "gate":
            self.text_proj = nn.Linear(text_dim, int(mm_hidden))
            self.img_proj = nn.Linear(proj_dim, int(mm_hidden))
            self.gate = nn.Linear(int(mm_hidden) * 2, int(mm_hidden))
            in_dim = int(mm_hidden)
        else:
            self.text_proj = nn.Linear(text_dim, int(mm_hidden))
            self.img_proj = nn.Linear(proj_dim, int(mm_hidden))
            in_dim = int(mm_hidden) * 2

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, int(mm_hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(mm_hidden), int(num_labels)),
        )

    def freeze_text(self) -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad = False

    def freeze_image(self) -> None:
        for p in self.image_encoder.parameters():
            p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        enc_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            enc_kwargs["token_type_ids"] = token_type_ids

        text_out = self.text_encoder(**enc_kwargs)
        text_hidden = getattr(text_out, "last_hidden_state", None)
        if text_hidden is None:
            raise RuntimeError("Text encoder did not return last_hidden_state")

        if self.fusion == "cross_attn":
            vision_out = self.image_encoder.vision_model(pixel_values=pixel_values)
            img_hidden = getattr(vision_out, "last_hidden_state", None)
            if img_hidden is None:
                if isinstance(vision_out, (tuple, list)) and len(vision_out) > 0:
                    img_hidden = vision_out[0]
                else:
                    raise RuntimeError("Unexpected CLIP vision_model output type; cannot read last_hidden_state")

            text_h = torch.relu(self.text_proj(text_hidden))
            img_h = torch.relu(self.img_proj(img_hidden))

            text_cls = text_h[:, :1, :]
            img_cls = img_h[:, :1, :]

            t_att, _ = self.text_to_image_attn(text_cls, img_h, img_h)
            t_att = self.layer_norm_t(t_att + text_cls)

            key_padding_mask = (attention_mask == 0)
            i_att, _ = self.image_to_text_attn(img_cls, text_h, text_h, key_padding_mask=key_padding_mask)
            i_att = self.layer_norm_i(i_att + img_cls)

            fused = torch.cat([t_att.squeeze(1), i_att.squeeze(1)], dim=-1)
            logits = self.classifier(self.drop(fused))
        else:
            pool = getattr(text_out, "pooler_output", None)
            if pool is None:
                pool = text_hidden[:, 0]
            text_vec = torch.relu(self.text_proj(self.drop(pool)))
            img_vec = self.image_encoder.get_image_features(pixel_values=pixel_values)
            img_vec = torch.relu(self.img_proj(self.drop(img_vec)))

            if self.fusion == "gate":
                g = torch.sigmoid(self.gate(torch.cat([text_vec, img_vec], dim=-1)))
                fused = g * text_vec + (1.0 - g) * img_vec
                logits = self.classifier(self.drop(fused))
            else:
                fused = torch.cat([text_vec, img_vec], dim=-1)
                logits = self.classifier(self.drop(fused))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return _Out(loss=loss, logits=logits)


def eval_model(model, loader, device: str, show_progress: bool = False, desc: str = "eval", return_logits: bool = False) -> Dict:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_logits: List[np.ndarray] = []
    losses: List[float] = []

    with torch.no_grad():
        it = loader
        if show_progress:
            try:
                from tqdm import tqdm  # type: ignore

                it = tqdm(loader, desc=str(desc), unit="batch")
            except Exception:
                it = loader

        for batch, y, _ in it:
            for k, v in batch.items():
                batch[k] = v.to(device)
            y = y.to(device)
            out = model(**batch, labels=y)
            loss = out.loss
            logits = out.logits
            preds = torch.argmax(logits, dim=-1)

            losses.append(float(loss.detach().cpu().item()))
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(y.detach().cpu().tolist())
            if return_logits:
                all_logits.append(logits.detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro") if all_labels else 0.0
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted") if all_labels else 0.0
    cm = confusion_matrix(all_labels, all_preds) if all_labels else None
    report = (
        classification_report(all_labels, all_preds, digits=4, zero_division=0)
        if all_labels
        else ""
    )

    res = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "cm": cm,
        "report": report,
    }
    if return_logits:
        res["logits"] = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 0))
        res["labels"] = np.array(all_labels, dtype=np.int64)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="semeval", choices=["semeval", "tombert_twitter", "tombert_twitter2015"])

    ap.add_argument("--manifest", type=str, default="")
    ap.add_argument("--train_splits", type=str, default="train")
    ap.add_argument("--dev_splits", type=str, default="dev,devtest")
    ap.add_argument("--test_splits", type=str, default="test")

    ap.add_argument("--text_field", type=str, default="text")

    ap.add_argument("--append_emoji", action="store_true")
    ap.add_argument("--append_emoticon", action="store_true")
    ap.add_argument("--append_max_items", type=int, default=0)

    ap.add_argument("--emoji_branch_source", type=str, default="none", choices=["none", "emoji", "emoticon"])
    ap.add_argument("--emoji_branch_fusion", type=str, default="concat", choices=["concat", "gate"])
    ap.add_argument("--emoji_branch_emb_dim", type=int, default=64)
    ap.add_argument("--emoji_branch_max_len", type=int, default=8)
    ap.add_argument("--emoji_branch_min_freq", type=int, default=1)
    ap.add_argument("--emoji_branch_vocab_max_size", type=int, default=0)

    ap.add_argument("--use_image", action="store_true")
    ap.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    ap.add_argument("--mm_fusion", type=str, default="cross_attn", choices=["concat", "gate", "cross_attn"])
    ap.add_argument("--mm_hidden", type=int, default=256)
    ap.add_argument("--mm_heads", type=int, default=4)
    ap.add_argument("--mm_dropout", type=float, default=0.2)
    ap.add_argument("--on_bad_image", type=str, default="blank", choices=["blank", "raise"])
    ap.add_argument("--freeze_image_encoder", action="store_true")
    ap.add_argument("--no_freeze_image_encoder", action="store_true")
    ap.add_argument("--freeze_text_encoder", action="store_true")

    ap.add_argument("--model", type=str, default="roberta-base")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--progress", action="store_true")

    ap.add_argument("--max_train_samples", type=int, default=0)
    ap.add_argument("--max_dev_samples", type=int, default=0)
    ap.add_argument("--max_test_samples", type=int, default=0)

    ap.add_argument("--standardize_lower", action="store_true")
    ap.add_argument("--standardize_replace_url", action="store_true")
    ap.add_argument("--standardize_replace_mention", action="store_true")
    ap.add_argument("--standardize_replace_hashtag", action="store_true")

    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="")

    ap.add_argument("--run_name", type=str, default="")
    ap.add_argument("--out_json", type=str, default="")

    ap.add_argument("--save_best_ckpt", action="store_true")
    ap.add_argument("--ckpt_dir", type=str, default="")
    ap.add_argument("--save_test_logits", action="store_true", help="保存测试集 logits/labels 到 npz 便于多 seed 集成")
    ap.add_argument("--rdrop_alpha", type=float, default=0.0, help="R-Drop KL 权重，>0 启用（常用 0.5-1.0）")
    ap.add_argument("--fgm_eps", type=float, default=0.0, help="FGM 对抗扰动 epsilon，>0 启用（常用 0.5-1.0）")
    ap.add_argument("--distill_logits_path", type=str, default="", help="用于蒸馏的教师 logits .npz 路径（在 train 样本上），启用蒸馏")
    ap.add_argument("--distill_alpha", type=float, default=0.7, help="蒸馏 loss 权重（1-alpha 为硬标签 loss 权重）")
    ap.add_argument("--distill_temperature", type=float, default=2.0, help="蒸馏温度")
    ap.add_argument("--best_metric", type=str, default="macro_f1", choices=["macro_f1", "acc", "weighted_f1"])
    ap.add_argument("--patience", type=int, default=0)

    ap.add_argument("--seed", type=int, default=42)

    # ── 新增：训练优化参数 ──────────────────────────────────────────────
    ap.add_argument("--lr_head", type=float, default=0.0,
                    help="若 >0，则对编码器使用 --lr，对 fusion head 使用本值（差分学习率）")
    ap.add_argument("--warmup_ratio", type=float, default=0.0,
                    help="线性 warmup 占总训练步数的比例，0 表示不启用")
    ap.add_argument("--lr_scheduler", type=str, default="cosine",
                    choices=["cosine", "linear", "none"],
                    help="warmup 结束后的学习率调度策略")
    ap.add_argument("--grad_clip", type=float, default=0.0,
                    help="梯度裁剪最大范数，0 表示不裁剪")
    ap.add_argument("--label_smoothing", type=float, default=0.0,
                    help="标签平滑系数，0 表示不启用")
    ap.add_argument("--gaussian_sigma", type=float, default=0.0,
                    help="高斯软标签 sigma（>0 时替代 label_smoothing，适合有序类别）")
    # ───────────────────────────────────────────────────────────────────

    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    if args.dataset == "semeval":
        manifest_paths = [args.manifest or str(DEFAULT_SEMEVAL_MANIFEST)]
        label_map = {"positive": 0, "neutral": 1, "negative": 2}
        label_semantics = {"positive": 0, "neutral": 1, "negative": 2}
    else:
        if args.dataset == "tombert_twitter":
            base_dir = DEFAULT_TOMBERT_TWITTER_DIR
        else:
            base_dir = PROJECT_ROOT / "data" / "processed" / "tombert_absa" / "twitter2015"

        if args.manifest:
            manifest_paths = [args.manifest]
        else:
            manifest_paths = [
                str(base_dir / "manifest_train.jsonl"),
                str(base_dir / "manifest_dev.jsonl"),
                str(base_dir / "manifest_test.jsonl"),
            ]
        label_map = None
        label_semantics = {"negative": 0, "neutral": 1, "positive": 2}

    train_splits = [s.strip() for s in str(args.train_splits).split(",") if s.strip()]
    dev_splits = [s.strip() for s in str(args.dev_splits).split(",") if s.strip()]
    test_splits = [s.strip() for s in str(args.test_splits).split(",") if s.strip()]

    text_cfg = TextStandardizeConfig(
        unescape=True,
        lower=bool(args.standardize_lower),
        normalize_whitespace=True,
        replace_url=bool(args.standardize_replace_url),
        replace_mention=bool(args.standardize_replace_mention),
        replace_hashtag=bool(args.standardize_replace_hashtag),
    )

    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

    cache_dir = args.cache_dir.strip() if args.cache_dir else ""
    if not cache_dir and DEFAULT_HF_CACHE_DIR.exists():
        cache_dir = str(DEFAULT_HF_CACHE_DIR)
    cache_dir = cache_dir if cache_dir else None

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        cache_dir=cache_dir,
        local_files_only=bool(args.local_files_only),
    )

    if bool(args.append_emoji) or bool(args.append_emoticon):
        special_tokens = []
        if bool(args.append_emoji):
            special_tokens.append("<EMOJI>")
        if bool(args.append_emoticon):
            special_tokens.append("<EMOTICON>")
        if special_tokens:
            tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    branch_source = str(args.emoji_branch_source)
    need_emoji_list = branch_source == "emoji"
    need_emoticon_list = branch_source == "emoticon"

    use_image = bool(args.use_image)
    image_processor = None
    freeze_image = False
    if use_image and args.dataset == "semeval":
        raise ValueError("--use_image is only supported for TomBERT manifests")
    if use_image and branch_source != "none":
        raise ValueError("For experimental clarity, do not combine --use_image with --emoji_branch_source")

    train_ds = ManifestTextDataset(
        manifest_paths=manifest_paths,
        splits=train_splits,
        label_map=label_map,
        text_field=str(args.text_field),
        text_cfg=text_cfg,
        return_image=bool(use_image),
        require_image_exists=bool(use_image),
        project_root=PROJECT_ROOT,
        return_emoji=bool(need_emoji_list),
        return_emoticon=bool(need_emoticon_list),
        append_emoji=bool(args.append_emoji),
        append_emoticon=bool(args.append_emoticon),
        append_max_items=int(args.append_max_items),
        max_samples=int(args.max_train_samples),
    )
    dev_ds = ManifestTextDataset(
        manifest_paths=manifest_paths,
        splits=dev_splits,
        label_map=label_map,
        text_field=str(args.text_field),
        text_cfg=text_cfg,
        return_image=bool(use_image),
        require_image_exists=bool(use_image),
        project_root=PROJECT_ROOT,
        return_emoji=bool(need_emoji_list),
        return_emoticon=bool(need_emoticon_list),
        append_emoji=bool(args.append_emoji),
        append_emoticon=bool(args.append_emoticon),
        append_max_items=int(args.append_max_items),
        max_samples=int(args.max_dev_samples),
    )
    test_ds = ManifestTextDataset(
        manifest_paths=manifest_paths,
        splits=test_splits,
        label_map=label_map,
        text_field=str(args.text_field),
        text_cfg=text_cfg,
        return_image=bool(use_image),
        require_image_exists=bool(use_image),
        project_root=PROJECT_ROOT,
        return_emoji=bool(need_emoji_list),
        return_emoticon=bool(need_emoticon_list),
        append_emoji=bool(args.append_emoji),
        append_emoticon=bool(args.append_emoticon),
        append_max_items=int(args.append_max_items),
        max_samples=int(args.max_test_samples),
    )

    if len(train_ds) == 0:
        raise RuntimeError("Empty train dataset after filtering splits")

    all_labels = [int(x["label"]) for x in train_ds.items]
    num_labels = (max(all_labels) + 1) if all_labels else 0
    if num_labels <= 0:
        raise RuntimeError("Failed to infer num_labels from training labels")

    emoji_vocab = None
    emoticon_vocab = None
    aux_pad_id = 0
    if branch_source != "none":
        if branch_source == "emoji":
            cnt = Counter()
            for x in train_ds.items:
                cnt.update([str(t) for t in x.get("emoji_list", [])])
            toks = [t for t, c in cnt.most_common() if int(c) >= int(args.emoji_branch_min_freq)]
            if int(args.emoji_branch_vocab_max_size) > 0:
                toks = toks[: int(args.emoji_branch_vocab_max_size)]
            emoji_vocab = {"<PAD>": 0, "<UNK>": 1}
            for t in toks:
                if t not in emoji_vocab:
                    emoji_vocab[t] = len(emoji_vocab)
        else:
            cnt = Counter()
            for x in train_ds.items:
                cnt.update([str(t) for t in x.get("emoticon_list", [])])
            toks = [t for t, c in cnt.most_common() if int(c) >= int(args.emoji_branch_min_freq)]
            if int(args.emoji_branch_vocab_max_size) > 0:
                toks = toks[: int(args.emoji_branch_vocab_max_size)]
            emoticon_vocab = {"<PAD>": 0, "<UNK>": 1}
            for t in toks:
                if t not in emoticon_vocab:
                    emoticon_vocab[t] = len(emoticon_vocab)

        aux_pad_id = 0

    if use_image:
        from transformers import CLIPModel, CLIPProcessor

        text_encoder = AutoModel.from_pretrained(
            args.model,
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        )
        if len(tokenizer) != int(getattr(text_encoder, "get_input_embeddings")().num_embeddings):
            text_encoder.resize_token_embeddings(len(tokenizer))

        image_encoder = CLIPModel.from_pretrained(
            str(args.clip_model),
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        )

        model = TextImageFusionClassifier(
            text_encoder=text_encoder,
            image_encoder=image_encoder,
            num_labels=int(num_labels),
            fusion=str(args.mm_fusion),
            mm_hidden=int(args.mm_hidden),
            num_heads=int(args.mm_heads),
            dropout=float(args.mm_dropout),
        )

        freeze_image = True
        if bool(args.no_freeze_image_encoder):
            freeze_image = False
        elif bool(args.freeze_image_encoder):
            freeze_image = True
        else:
            freeze_image = True
        if freeze_image:
            model.freeze_image()
        if bool(args.freeze_text_encoder):
            model.freeze_text()

        image_processor = CLIPProcessor.from_pretrained(
            str(args.clip_model),
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        )

    elif branch_source != "none":
        text_encoder = AutoModel.from_pretrained(
            args.model,
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        )
        if len(tokenizer) != int(getattr(text_encoder, "get_input_embeddings")().num_embeddings):
            text_encoder.resize_token_embeddings(len(tokenizer))

        if branch_source == "emoji":
            aux_vocab_size = len(emoji_vocab or {"<PAD>": 0, "<UNK>": 1})
        else:
            aux_vocab_size = len(emoticon_vocab or {"<PAD>": 0, "<UNK>": 1})

        model = TextAuxFusionClassifier(
            text_encoder=text_encoder,
            num_labels=int(num_labels),
            aux_vocab_size=int(aux_vocab_size),
            aux_pad_id=int(aux_pad_id),
            aux_emb_dim=int(args.emoji_branch_emb_dim),
            fusion=str(args.emoji_branch_fusion),
            aux_source=str(branch_source),
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model,
            num_labels=int(num_labels),
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        )
        if bool(args.append_emoji) or bool(args.append_emoticon):
            model.resize_token_embeddings(len(tokenizer))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 强制 fp32：避免某些 HF 模型（如 DeBERTa-v3-large）默认 fp16 权重导致训练溢出 NaN
    model = model.to(dtype=torch.float32)
    model.to(device)

    collate_fn = build_text_collate_fn(
        tokenizer,
        max_length=int(args.max_length),
        include_extra=False,
        emoji_vocab=emoji_vocab,
        emoticon_vocab=emoticon_vocab,
        emoji_max_len=int(args.emoji_branch_max_len) if emoji_vocab is not None else 0,
        emoticon_max_len=int(args.emoji_branch_max_len) if emoticon_vocab is not None else 0,
        image_processor=(image_processor if use_image else None),
        on_bad_image=("blank" if str(args.on_bad_image) == "blank" else "raise"),
    )

    # ── 蒸馏：把教师 logits 挂到每个 train item 上，并用包装 collate 传出 ───
    _distill_path = str(getattr(args, "distill_logits_path", "") or "")
    train_collate = collate_fn
    if _distill_path:
        dz = np.load(_distill_path)
        t_logits_np = dz["logits"].astype(np.float32)
        if t_logits_np.shape[0] != len(train_ds.items):
            raise RuntimeError(
                f"教师 logits 样本数 {t_logits_np.shape[0]} 与 train items {len(train_ds.items)} 不匹配"
            )
        for i, it in enumerate(train_ds.items):
            it["_teacher_logits"] = t_logits_np[i]

        def train_collate(batch):
            mb, labels, extra = collate_fn(batch)
            t = torch.tensor(np.stack([x["_teacher_logits"] for x in batch], axis=0), dtype=torch.float32)
            if extra is None:
                extra = {}
            extra["teacher_logits"] = t
            return mb, labels, extra

    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0, collate_fn=train_collate)
    dev_loader = DataLoader(dev_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0, collate_fn=collate_fn)

    # ── 差分学习率 optimizer ────────────────────────────────────────────
    if use_image and float(args.lr_head) > 0:
        encoder_names = {"text_encoder", "image_encoder"}
        encoder_params = [p for n, p in model.named_parameters()
                          if any(n.startswith(pfx) for pfx in encoder_names)]
        head_params = [p for n, p in model.named_parameters()
                       if not any(n.startswith(pfx) for pfx in encoder_names)]
        optimizer = torch.optim.AdamW(
            [{"params": encoder_params, "lr": float(args.lr)},
             {"params": head_params,    "lr": float(args.lr_head)}],
            weight_decay=float(args.weight_decay),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
    # ───────────────────────────────────────────────────────────────────

    steps_per_epoch = max(1, math.ceil(len(train_loader)))
    total_train_steps = steps_per_epoch * int(args.epochs)

    # ── Warmup + LR scheduler ──────────────────────────────────────────
    warmup_steps = max(1, int(total_train_steps * float(args.warmup_ratio))) if float(args.warmup_ratio) > 0 else 0
    scheduler = None
    if str(args.lr_scheduler) != "none":
        try:
            from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
            if str(args.lr_scheduler) == "cosine":
                scheduler = get_cosine_schedule_with_warmup(
                    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_train_steps
                )
            elif str(args.lr_scheduler) == "linear":
                scheduler = get_linear_schedule_with_warmup(
                    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_train_steps
                )
        except ImportError:
            print("[WARN] transformers scheduler not available; skipping")
    # ───────────────────────────────────────────────────────────────────

    # ── Label smoothing / Gaussian soft-label loss ─────────────────────
    _gaussian_sigma = float(getattr(args, 'gaussian_sigma', 0.0))
    if _gaussian_sigma > 0:
        _cls = torch.arange(num_labels, dtype=torch.float32)
        _mat = torch.zeros(num_labels, num_labels)
        for _c in range(num_labels):
            _w = torch.exp(-0.5 * ((_cls - _c) / _gaussian_sigma) ** 2)
            _mat[_c] = _w / _w.sum()
        _soft_mat = _mat.to(device)   # (C, C)
        def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            soft = _soft_mat[targets]   # (B, C)
            return F.kl_div(F.log_softmax(logits, dim=-1), soft, reduction='batchmean')
        print(f"Gaussian soft labels: sigma={_gaussian_sigma}")
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
    # ───────────────────────────────────────────────────────────────────

    print(f"Train/dev/test: {len(train_ds)}/{len(dev_ds)}/{len(test_ds)}")
    print(f"Device: {device}")
    print(f"Steps/epoch: {steps_per_epoch}  total={total_train_steps}  warmup={warmup_steps}")
    if float(args.lr_head) > 0:
        print(f"Differential LR: encoders={args.lr}  head={args.lr_head}")
    if float(args.label_smoothing) > 0:
        print(f"Label smoothing: {args.label_smoothing}")
    if float(args.grad_clip) > 0:
        print(f"Grad clip: {args.grad_clip}")

    # --- results bookkeeping ---
    if args.run_name.strip():
        run_name = args.run_name.strip()
    else:
        run_name = f"{args.dataset}__{args.model.replace('/', '_')}__bs{int(args.batch_size)}__ep{int(args.epochs)}"

    if args.out_json.strip():
        out_json = Path(args.out_json)
    else:
        DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = DEFAULT_RESULTS_DIR / f"text_only_baseline__{run_name}.json"

    ckpt_dir = args.ckpt_dir.strip() if isinstance(args.ckpt_dir, str) else ""
    if not ckpt_dir:
        ckpt_dir = str(PROJECT_ROOT / "models")
    ckpt_dir_p = Path(ckpt_dir)
    ckpt_dir_p.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir_p / f"{run_name}__best.pth"

    results = {
        "run_name": run_name,
        "dataset": str(args.dataset),
        "manifest_paths": manifest_paths,
        "label_semantics": label_semantics,
        "text_field": str(args.text_field),
        "append_emoji": bool(args.append_emoji),
        "append_emoticon": bool(args.append_emoticon),
        "append_max_items": int(args.append_max_items),
        "emoji_branch": {
            "source": str(args.emoji_branch_source),
            "fusion": str(args.emoji_branch_fusion),
            "emb_dim": int(args.emoji_branch_emb_dim),
            "max_len": int(args.emoji_branch_max_len),
            "min_freq": int(args.emoji_branch_min_freq),
            "vocab_max_size": int(args.emoji_branch_vocab_max_size),
            "vocab_size": int(len(emoji_vocab) if emoji_vocab is not None else (len(emoticon_vocab) if emoticon_vocab is not None else 0)),
        },
        "image_branch": {
            "enabled": bool(use_image),
            "clip_model": str(args.clip_model) if use_image else "",
            "fusion": str(args.mm_fusion) if use_image else "",
            "mm_hidden": int(args.mm_hidden) if use_image else 0,
            "mm_heads": int(args.mm_heads) if use_image else 0,
            "mm_dropout": float(args.mm_dropout) if use_image else 0.0,
            "on_bad_image": str(args.on_bad_image) if use_image else "",
            "freeze_image_encoder": bool(freeze_image) if use_image else False,
            "freeze_text_encoder": bool(args.freeze_text_encoder) if use_image else False,
        },
        "splits": {
            "train": train_splits,
            "dev": dev_splits,
            "test": test_splits,
        },
        "model": str(args.model),
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_head": float(args.lr_head),
        "warmup_ratio": float(args.warmup_ratio),
        "lr_scheduler": str(args.lr_scheduler),
        "grad_clip": float(args.grad_clip),
        "label_smoothing": float(args.label_smoothing),
        "seed": int(args.seed),
        "versions": {
            "python": __import__("sys").version,
            "torch": str(getattr(torch, "__version__", "")),
            "numpy": str(getattr(np, "__version__", "")),
            "transformers": str(__import__("transformers").__version__),
        },
        "tokenizer_info": {
            "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0)),
            "len": int(len(tokenizer)),
            "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        },
        "cache_dir": cache_dir,
        "local_files_only": bool(args.local_files_only),
        "text_standardize": {
            "lower": bool(args.standardize_lower),
            "replace_url": bool(args.standardize_replace_url),
            "replace_mention": bool(args.standardize_replace_mention),
            "replace_hashtag": bool(args.standardize_replace_hashtag),
        },
        "sizes": {
            "train": len(train_ds),
            "dev": len(dev_ds),
            "test": len(test_ds),
        },
        "num_labels": int(num_labels),
        "history": [],
        "test": None,
    }

    best_dev = None
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    # ── R-Drop / FGM / 蒸馏 配置 ───────────────────────────────────────
    rdrop_alpha = float(getattr(args, "rdrop_alpha", 0.0))
    use_rdrop = rdrop_alpha > 0.0
    fgm_eps = float(getattr(args, "fgm_eps", 0.0))
    use_fgm = fgm_eps > 0.0
    fgm = FGM(model, eps=fgm_eps) if use_fgm else None

    use_distill = bool(str(getattr(args, "distill_logits_path", "") or ""))
    distill_alpha = float(getattr(args, "distill_alpha", 0.7))
    distill_T = float(getattr(args, "distill_temperature", 2.0))
    if use_distill:
        print(f"蒸馏启用: alpha={distill_alpha}, T={distill_T}")

    if use_rdrop:
        print(f"R-Drop 启用: alpha={rdrop_alpha}")
    if use_fgm:
        print(f"FGM 启用: eps={fgm_eps}")
    # ──────────────────────────────────────────────────────────────────

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses: List[float] = []
        train_it = train_loader
        if bool(args.progress):
            try:
                from tqdm import tqdm  # type: ignore

                train_it = tqdm(train_loader, desc=f"train epoch {epoch}", unit="batch")
            except Exception:
                train_it = train_loader

        for step, (batch, y, extra) in enumerate(train_it, start=1):
            for k, v in batch.items():
                batch[k] = v.to(device)
            y = y.to(device)

            out = model(**batch, labels=y)
            # ── 使用 label_smoothing / gaussian loss ──────────────────
            if float(args.label_smoothing) > 0 or _gaussian_sigma > 0:
                loss = loss_fn(out.logits, y)
            else:
                loss = out.loss
            # ──────────────────────────────────────────────────────────

            # ── 蒸馏 loss ──────────────────────────────────────────────
            if use_distill and isinstance(extra, dict) and "teacher_logits" in extra:
                t_batch = extra["teacher_logits"].to(device)
                T = distill_T
                student_lp = F.log_softmax(out.logits / T, dim=-1)
                teacher_p = F.softmax(t_batch / T, dim=-1)
                kd_loss = F.kl_div(student_lp, teacher_p, reduction="batchmean") * (T * T)
                loss = distill_alpha * kd_loss + (1.0 - distill_alpha) * loss
            # ──────────────────────────────────────────────────────────

            # ── R-Drop：第二次前向 + 对称 KL ─────────────────────────────
            if use_rdrop:
                out2 = model(**batch, labels=y)
                if float(args.label_smoothing) > 0 or _gaussian_sigma > 0:
                    loss2 = loss_fn(out2.logits, y)
                else:
                    loss2 = out2.loss
                ce_loss = 0.5 * (loss + loss2)
                kl_loss = rdrop_kl_loss(out.logits, out2.logits)
                loss = ce_loss + rdrop_alpha * kl_loss
            # ──────────────────────────────────────────────────────────

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # ── FGM 对抗训练：扰动后再前向+反向，梯度累积 ────────────────
            if use_fgm and fgm is not None:
                fgm.attack()
                out_adv = model(**batch, labels=y)
                if float(args.label_smoothing) > 0 or _gaussian_sigma > 0:
                    loss_adv = loss_fn(out_adv.logits, y)
                else:
                    loss_adv = out_adv.loss
                loss_adv.backward()
                fgm.restore()
            # ──────────────────────────────────────────────────────────

            # ── 梯度裁剪 ───────────────────────────────────────────────
            if float(args.grad_clip) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            # ──────────────────────────────────────────────────────────
            optimizer.step()
            # ── scheduler step ─────────────────────────────────────────
            if scheduler is not None:
                scheduler.step()
            # ──────────────────────────────────────────────────────────
            losses.append(float(loss.detach().cpu().item()))

            log_every = int(args.log_every)
            if log_every > 0 and (step == 1 or step % log_every == 0 or step == len(train_loader)):
                cur = float(np.mean(losses)) if losses else 0.0
                print(f"train epoch {epoch}: step {step}/{len(train_loader)} loss_avg {cur:.4f}")
            if bool(args.progress):
                try:
                    train_it.set_postfix(loss_avg=(float(np.mean(losses)) if losses else 0.0))  # type: ignore[attr-defined]
                except Exception:
                    pass

        dev_metrics = eval_model(model, dev_loader, device, show_progress=bool(args.progress), desc=f"dev epoch {epoch}")
        epoch_train_loss = float(np.mean(losses)) if losses else 0.0
        print(
            f"Epoch {epoch:3d} | train_loss {epoch_train_loss:.4f} | "
            f"dev_loss {dev_metrics['loss']:.4f} | dev_acc {dev_metrics['acc']:.4f} | "
            f"dev_macro_f1 {dev_metrics['macro_f1']:.4f} | dev_weighted_f1 {dev_metrics['weighted_f1']:.4f}"
        )

        metric_name = str(args.best_metric)
        cur_dev = float(dev_metrics.get(metric_name, 0.0))
        improved = best_dev is None or cur_dev > float(best_dev)
        if improved:
            best_dev = cur_dev
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = int(epoch)
            epochs_no_improve = 0
            if bool(args.save_best_ckpt):
                torch.save(
                    {
                        "epoch": int(epoch),
                        "best_metric": metric_name,
                        "best_value": float(best_dev),
                        "model_state_dict": best_state,
                        "run_name": str(run_name),
                        "args": vars(args),
                    },
                    best_ckpt_path,
                )
        else:
            epochs_no_improve += 1
            if int(args.patience) > 0 and epochs_no_improve >= int(args.patience):
                print(f"Early stopping on epoch {epoch}: no improvement for {epochs_no_improve} epoch(s) (best {metric_name}={best_dev:.4f} at epoch {best_epoch})")
                break

        results["history"].append(
            {
                "epoch": int(epoch),
                "train_loss": float(epoch_train_loss),
                "dev": {
                    "loss": float(dev_metrics["loss"]),
                    "acc": float(dev_metrics["acc"]),
                    "macro_f1": float(dev_metrics["macro_f1"]),
                    "weighted_f1": float(dev_metrics["weighted_f1"]),
                },
            }
        )

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_metrics = eval_model(model, test_loader, device, show_progress=bool(args.progress), desc="test", return_logits=bool(args.save_test_logits))
    if bool(args.save_test_logits):
        logits_path = out_json.with_suffix(".test_logits.npz") if out_json.suffix else Path(str(out_json) + ".test_logits.npz")
        logits_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(logits_path), logits=test_metrics["logits"], labels=test_metrics["labels"])
        print(f"Saved test logits: {logits_path}")
    print("=== Test ===")
    print(
        f"test_loss {test_metrics['loss']:.4f} | test_acc {test_metrics['acc']:.4f} | "
        f"test_macro_f1 {test_metrics['macro_f1']:.4f} | test_weighted_f1 {test_metrics['weighted_f1']:.4f}"
    )
    if test_metrics["cm"] is not None:
        print("Confusion matrix:")
        print(test_metrics["cm"])
    if test_metrics["report"]:
        print("Classification report:")
        print(test_metrics["report"])

    results["test"] = {
        "loss": float(test_metrics["loss"]),
        "acc": float(test_metrics["acc"]),
        "macro_f1": float(test_metrics["macro_f1"]),
        "weighted_f1": float(test_metrics["weighted_f1"]),
        "cm": test_metrics["cm"].tolist() if test_metrics["cm"] is not None else None,
        "report": str(test_metrics["report"]),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved results: {out_json}")


if __name__ == "__main__":
    main()