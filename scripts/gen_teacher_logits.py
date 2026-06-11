"""用 8 个 train+dev 上训练的 ckpt 在 train+dev 样本上做集成推理，生成教师 logits"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from manifest_text_dataset import ManifestTextDataset, TextStandardizeConfig, build_text_collate_fn
from train_text_baseline_manifest_v2 import TextAuxFusionClassifier

PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"
CKPT_ROOT = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / "hf_cache"
LABEL_MAP = {"positive": 0, "neutral": 1, "negative": 2}

# 8 个一致 ckpt，全部 train+dev 训练，sentlatest backbone
MODEL_GROUPS = [
    ("text_v2_sl_devmerged_seed{s}", [0, 1, 2, 3, 42]),
    ("text_v2_sl_rdfgm_seed{s}", [0, 1, 42]),
]
BACKBONE = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=str, default="train,dev")
    ap.add_argument("--output", type=str, default=str(PROJECT_ROOT / "results" / "teacher_logits_train_dev.npz"))
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_length", type=int, default=128)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits_list = [s.strip() for s in args.splits.split(",") if s.strip()]

    text_cfg = TextStandardizeConfig(
        unescape=True,
        lower=False,
        normalize_whitespace=True,
        replace_url=False,
        replace_mention=False,
        replace_hashtag=False,
    )
    ds = ManifestTextDataset(
        manifest_paths=[str(DEFAULT_MANIFEST)],
        splits=splits_list,
        label_map=LABEL_MAP,
        text_field="text",
        text_cfg=text_cfg,
        return_emoji=True,
        append_emoji=True,
        append_emoticon=False,
        append_max_items=4,
    )
    print(f"Dataset size: {len(ds)}")

    # tokenizer + 添加 <EMOJI> 特殊 token
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(BACKBONE, cache_dir=str(CACHE_DIR), local_files_only=True, use_fast=True)
    tok.add_special_tokens({"additional_special_tokens": ["<EMOJI>"]})

    # 单 emoji vocab（与训练一致：因为 train+dev 中没有 emoji，vocab 仅 PAD/UNK）
    from collections import Counter
    cnt = Counter()
    for it in ds.items:
        cnt.update([str(t) for t in it.get("emoji_list", []) or []])
    toks = [t for t, c in cnt.most_common() if c >= 1]
    emoji_vocab = {"<PAD>": 0, "<UNK>": 1}
    for t in toks:
        if t not in emoji_vocab:
            emoji_vocab[t] = len(emoji_vocab)
    print(f"emoji vocab size: {len(emoji_vocab)}")

    collate = build_text_collate_fn(
        tok,
        max_length=int(args.max_length),
        include_extra=False,
        emoji_vocab=emoji_vocab,
        emoticon_vocab=None,
        emoji_max_len=8,
        emoticon_max_len=0,
        image_processor=None,
    )
    loader = DataLoader(ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0, collate_fn=collate)

    labels = np.array([int(x["label"]) for x in ds.items], dtype=np.int64)

    # 收集所有 ckpt
    ckpts = []
    for tmpl, seeds in MODEL_GROUPS:
        for s in seeds:
            d = CKPT_ROOT / tmpl.format(s=s)
            if not d.exists():
                print(f"[MISS] {d}")
                continue
            cands = list(d.glob("*best*.pth")) + list(d.glob("*.pth"))
            if not cands:
                print(f"[NO CKPT] {d}")
                continue
            ckpts.append((cands[0], s))
    print(f"Loaded {len(ckpts)} ckpts")

    accum = np.zeros((len(ds), 3), dtype=np.float64)
    count = 0

    for ckpt_path, seed in ckpts:
        print(f"\n--- {ckpt_path.parent.name} (seed={seed}) ---")
        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = obj["model_state_dict"]
        aux_w = sd["aux_emb.weight"]
        aux_vocab_size = int(aux_w.shape[0])
        aux_emb_dim = int(aux_w.shape[1])

        enc = AutoModel.from_pretrained(BACKBONE, cache_dir=str(CACHE_DIR), local_files_only=True)
        enc.resize_token_embeddings(len(tok))

        a = obj["args"]
        model = TextAuxFusionClassifier(
            text_encoder=enc,
            num_labels=3,
            aux_vocab_size=aux_vocab_size,
            aux_pad_id=0,
            aux_emb_dim=aux_emb_dim,
            fusion=str(a.get("emoji_branch_fusion", "gate")),
            aux_source=str(a.get("emoji_branch_source", "emoji")),
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            print(f"  MISSING keys: {missing[:5]} ... ({len(missing)})")
        if unexpected:
            print(f"  UNEXPECTED keys: {unexpected[:5]} ... ({len(unexpected)})")
        model.to(device).eval()

        all_logits = []
        with torch.no_grad():
            for batch, y, _ in loader:
                for k, v in batch.items():
                    batch[k] = v.to(device)
                out = model(**batch, labels=y.to(device))
                all_logits.append(out.logits.detach().cpu().numpy())
        lg = np.concatenate(all_logits, axis=0)
        preds = lg.argmax(axis=-1)
        acc = (preds == labels).mean()
        print(f"  train+dev acc={acc:.4f}")

        accum += softmax(lg)
        count += 1
        del model, enc
        torch.cuda.empty_cache()

    print(f"\nTotal models accumulated: {count}")
    avg_probs = accum / max(1, count)
    ens_acc = (avg_probs.argmax(axis=-1) == labels).mean()
    print(f"Ensemble train+dev acc: {ens_acc:.4f}")

    # 保存为 logits（log-prob）形式，方便 KD KL-loss 用
    eps = 1e-8
    teacher_logits = np.log(avg_probs + eps).astype(np.float32)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), logits=teacher_logits, probs=avg_probs.astype(np.float32), labels=labels)
    print(f"Saved teacher logits: {out_path}  shape={teacher_logits.shape}")


if __name__ == "__main__":
    main()
