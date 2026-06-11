"""使用加权 ensemble 给 TweetEval 未标注池生成 pseudo labels"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from manifest_text_dataset import build_text_collate_fn
from train_text_baseline_manifest_v2 import TextAuxFusionClassifier

PROJECT_ROOT = SCRIPT_DIR.parent
TWEETEVAL_ROOT = PROJECT_ROOT / "data" / "tweeteval-main" / "datasets"
CKPT_ROOT = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / "hf_cache"
RESULTS_DIR = PROJECT_ROOT / "results"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 池：排除 sentiment（避免与 SemEval 重叠），合并 train/val/test
POOL_TASKS = ["emoji", "emotion", "hate", "irony", "offensive", "stance"]
POOL_SPLITS = ["train", "val", "test"]

# 8 个 weighted ckpts，根据 5-fold CV 平均权重
TEACHERS = [
    # (ckpt_dir, backbone, weight)
    ("text_v2_sl_devmerged_seed42", "cardiffnlp/twitter-roberta-base-sentiment-latest", 0.4881),
    ("text_v2_sentlatest_long_seed3", "cardiffnlp/twitter-roberta-base-sentiment-latest", 0.2010),
    ("text_v2_debertaL_seed1", "microsoft/deberta-v3-large", 0.0852),
    ("text_v2_debertaLlong_seed1", "microsoft/deberta-v3-large", 0.0837),
    ("text_v2_debertaLlong_seed0", "microsoft/deberta-v3-large", 0.0608),
    ("text_v2_debertaLlong_seed42", "microsoft/deberta-v3-large", 0.0591),
    ("text_v2_bertweet_seed1", "vinai/bertweet-base", 0.0212),
    ("text_v2_debertaL_seed0", "microsoft/deberta-v3-large", 0.0001),  # tiny but include
]
# Note: weights re-normalized below


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class TextOnlyDataset(Dataset):
    def __init__(self, texts: List[str]):
        self.items = [{"text": t, "label": 0} for t in texts]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def load_pool() -> List[str]:
    texts = []
    for task in POOL_TASKS:
        for sp in POOL_SPLITS:
            f = TWEETEVAL_ROOT / task / f"{sp}_text.txt"
            if not f.exists():
                continue
            for ln in open(f, encoding="utf-8"):
                t = ln.strip()
                if t:
                    texts.append(t)
    return texts


def load_pool_from_file(path: Path, sample: int = 0, seed: int = 42) -> List[str]:
    texts = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            t = ln.strip()
            if t:
                texts.append(t)
    if sample and sample > 0 and sample < len(texts):
        rng = random.Random(seed)
        texts = rng.sample(texts, sample)
    return texts


def load_one_teacher(ckpt_dir: Path, backbone: str, device: str):
    cands = list(ckpt_dir.glob("*best*.pth")) + list(ckpt_dir.glob("*.pth"))
    if not cands:
        raise FileNotFoundError(f"no ckpt in {ckpt_dir}")
    obj = torch.load(str(cands[0]), map_location="cpu", weights_only=False)
    sd = obj["model_state_dict"]
    a = obj["args"]

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(backbone, cache_dir=str(CACHE_DIR), local_files_only=True, use_fast=True)
    if "<EMOJI>" not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": ["<EMOJI>"]})

    enc = AutoModel.from_pretrained(backbone, cache_dir=str(CACHE_DIR), local_files_only=True)
    enc = enc.to(dtype=torch.float32)
    if len(tok) != enc.get_input_embeddings().num_embeddings:
        enc.resize_token_embeddings(len(tok))

    aux_w = sd["aux_emb.weight"]
    aux_vocab_size = int(aux_w.shape[0])
    aux_emb_dim = int(aux_w.shape[1])

    model = TextAuxFusionClassifier(
        text_encoder=enc,
        num_labels=3,
        aux_vocab_size=aux_vocab_size,
        aux_pad_id=0,
        aux_emb_dim=aux_emb_dim,
        fusion=str(a.get("emoji_branch_fusion", "gate")),
        aux_source=str(a.get("emoji_branch_source", "emoji")),
    )
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_text_file", type=str, default="", help="if set, load one tweet per line from this file instead of TweetEval")
    ap.add_argument("--sample", type=int, default=0, help="if >0, randomly sample this many lines from pool")
    ap.add_argument("--out_tag", type=str, default="", help="suffix to add to output filenames")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = ("_" + args.out_tag) if args.out_tag else ""
    out_npz = RESULTS_DIR / f"pseudo_labels_pool{tag}.npz"
    out_jsonl = RESULTS_DIR / f"pseudo_labels_pool{tag}.jsonl"

    print("Loading pool ...")
    if args.pool_text_file:
        texts = load_pool_from_file(Path(args.pool_text_file), sample=args.sample, seed=args.seed)
    else:
        texts = load_pool()
    # 去重 + 简单过滤
    texts = list(dict.fromkeys(texts))  # dedup preserving order
    texts = [t for t in texts if 5 <= len(t) <= 500]
    print(f"Pool size: {len(texts)}")

    # 重新归一化权重
    weights = np.array([w for _, _, w in TEACHERS], dtype=np.float64)
    weights = weights / weights.sum()
    print(f"Teacher weights (normalized): {weights}")

    # 简易 emoji vocab：仅 PAD/UNK（与 SemEval 训练时一致：池中也几乎不会匹配 SemEval vocab）
    emoji_vocab = {"<PAD>": 0, "<UNK>": 1}

    accum = np.zeros((len(texts), 3), dtype=np.float64)
    ds = TextOnlyDataset(texts)

    for i, (ckpt_name, backbone, _) in enumerate(TEACHERS):
        ckpt_dir = CKPT_ROOT / ckpt_name
        print(f"\n[{i+1}/{len(TEACHERS)}] {ckpt_name} (w={weights[i]:.4f})")
        if not ckpt_dir.exists():
            print(f"  MISSING: {ckpt_dir}")
            continue
        model, tok = load_one_teacher(ckpt_dir, backbone, device)

        collate = build_text_collate_fn(
            tok, max_length=128, include_extra=False,
            emoji_vocab=emoji_vocab, emoticon_vocab=None,
            emoji_max_len=8, emoticon_max_len=0, image_processor=None,
        )
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, collate_fn=collate)

        all_logits = []
        with torch.no_grad():
            for bi, (batch, y, _) in enumerate(loader):
                for k, v in batch.items():
                    batch[k] = v.to(device)
                out = model(**batch, labels=y.to(device))
                all_logits.append(out.logits.detach().cpu().numpy())
                if bi % 50 == 0:
                    print(f"  batch {bi}/{len(loader)}", end="\r")
        lg = np.concatenate(all_logits, axis=0)
        probs = softmax(lg)
        accum += probs * weights[i]
        del model
        torch.cuda.empty_cache()
        print(f"  done.")

    avg_probs = accum  # already weighted-summed
    hard = avg_probs.argmax(axis=-1)
    max_prob = avg_probs.max(axis=-1)

    # 统计
    print("\n=== Pseudo-label distribution ===")
    for c in range(3):
        n = (hard == c).sum()
        n_high = ((hard == c) & (max_prob >= 0.85)).sum()
        n_higher = ((hard == c) & (max_prob >= 0.90)).sum()
        print(f"  class {c}: total={n}  >=0.85={n_high}  >=0.90={n_higher}")

    # 保存
    np.savez_compressed(str(out_npz), probs=avg_probs.astype(np.float32),
                         hard=hard.astype(np.int64), max_prob=max_prob.astype(np.float32))
    print(f"Saved {out_npz}")

    import json
    with open(out_jsonl, "w", encoding="utf-8") as fo:
        for i, t in enumerate(texts):
            fo.write(json.dumps({
                "id": f"pseudo_{i}",
                "text": t,
                "soft_probs": avg_probs[i].tolist(),
                "hard_label": int(hard[i]),
                "max_prob": float(max_prob[i]),
            }, ensure_ascii=False) + "\n")
    print(f"Saved {out_jsonl}")


if __name__ == "__main__":
    main()
