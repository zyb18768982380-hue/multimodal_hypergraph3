"""Generate stronger pseudo-labels using current best base models.

Strategy: take the existing S140 pool probs (from old 8-teacher weighted
ensemble) as one *aggregate* signal, then run a few NEW strong teachers
that weren't in the old ensemble (DAPT, DeBERTaL/long, BERTweet) on the
same pool, and average. The result represents a closer approximation of
the current best stacker's predictions on the pool, without paying for
all 38 models' inference."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from manifest_text_dataset import build_text_collate_fn
from train_text_baseline_manifest_v2 import TextAuxFusionClassifier

PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CKPT_ROOT = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / "hf_cache"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# New teachers (not in the original gen_pseudo_labels.py TEACHERS list).
# Pick best seed per backbone for diversity.
NEW_TEACHERS = [
    ("text_v2_debertaL_dapt_seed0", "microsoft/deberta-v3-large"),
    ("text_v2_debertaL_seed0", "microsoft/deberta-v3-large"),
    ("text_v2_bertweet_seed1", "vinai/bertweet-base"),
]


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class TextDS(torch.utils.data.Dataset):
    def __init__(self, texts: List[str]):
        self.items = [{"text": t, "label": 0} for t in texts]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def load_one(ckpt_dir: Path, backbone: str, device: str):
    cands = list(ckpt_dir.glob("*best*.pth")) + list(ckpt_dir.glob("*.pth"))
    if not cands:
        raise FileNotFoundError(f"no ckpt in {ckpt_dir}")
    obj = torch.load(str(cands[0]), map_location="cpu", weights_only=False)
    sd = obj["model_state_dict"]
    a = obj["args"]

    from transformers import AutoTokenizer, AutoModel
    # DAPT backbone is local dir; otherwise HF id (cached).
    if backbone == "microsoft/deberta-v3-large" and "dapt" in str(ckpt_dir).lower():
        tok_path = str(PROJECT_ROOT / "models" / "deberta_v3_large_dapt")
        enc_path = tok_path
        tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True, use_fast=True)
        enc = AutoModel.from_pretrained(enc_path, local_files_only=True)
    else:
        tok = AutoTokenizer.from_pretrained(backbone, cache_dir=str(CACHE_DIR), local_files_only=True, use_fast=True)
        enc = AutoModel.from_pretrained(backbone, cache_dir=str(CACHE_DIR), local_files_only=True)
    if "<EMOJI>" not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": ["<EMOJI>"]})
    enc = enc.to(dtype=torch.float32)
    if len(tok) != enc.get_input_embeddings().num_embeddings:
        enc.resize_token_embeddings(len(tok))

    aux_w = sd["aux_emb.weight"]
    model = TextAuxFusionClassifier(
        text_encoder=enc,
        num_labels=3,
        aux_vocab_size=int(aux_w.shape[0]),
        aux_pad_id=0,
        aux_emb_dim=int(aux_w.shape[1]),
        fusion=str(a.get("emoji_branch_fusion", "gate")),
        aux_source=str(a.get("emoji_branch_source", "emoji")),
    )
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old_jsonl", type=str, default=str(RESULTS_DIR / "pseudo_labels_pool_s140.jsonl"))
    ap.add_argument("--old_npz", type=str, default=str(RESULTS_DIR / "pseudo_labels_pool_s140.npz"))
    ap.add_argument("--top_n", type=int, default=100000, help="take top-N by old conf to limit inference cost")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out_tag", type=str, default="v3")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_npz = RESULTS_DIR / f"pseudo_labels_pool_{args.out_tag}.npz"
    out_jsonl = RESULTS_DIR / f"pseudo_labels_pool_{args.out_tag}.jsonl"

    print(f"Loading old pool from {args.old_npz} ...")
    old = np.load(args.old_npz)
    old_probs = old["probs"].astype(np.float64)  # (N, 3)
    N = old_probs.shape[0]
    old_max = old_probs.max(axis=-1)
    print(f"  old pool: N={N}, conf>=0.85 => {(old_max>=0.85).sum()}")

    # Load texts (line-aligned to old_npz rows)
    texts: List[str] = []
    with open(args.old_jsonl, encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            texts.append(o["text"])
    assert len(texts) == N, f"jsonl rows {len(texts)} != npz rows {N}"

    # Pick top-N by old conf
    idx = np.argsort(-old_max)[:args.top_n]
    idx.sort()  # keep order
    sel_texts = [texts[i] for i in idx]
    sel_old = old_probs[idx]
    print(f"Subset selected: {len(sel_texts)} (conf range [{old_max[idx].min():.3f}, {old_max[idx].max():.3f}])")

    # Run new teachers on subset
    emoji_vocab = {"<PAD>": 0, "<UNK>": 1}
    accum = np.zeros((len(sel_texts), 3), dtype=np.float64)
    n_t = len(NEW_TEACHERS)
    ds = TextDS(sel_texts)

    for i, (ckpt_name, backbone) in enumerate(NEW_TEACHERS):
        ckpt_dir = CKPT_ROOT / ckpt_name
        print(f"\n[{i+1}/{n_t}] {ckpt_name}")
        if not ckpt_dir.exists():
            print(f"  MISSING: {ckpt_dir}")
            continue
        model, tok = load_one(ckpt_dir, backbone, device)
        collate = build_text_collate_fn(
            tok, max_length=128, include_extra=False,
            emoji_vocab=emoji_vocab, emoticon_vocab=None,
            emoji_max_len=8, emoticon_max_len=0, image_processor=None,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
        all_logits = []
        with torch.no_grad():
            for bi, (batch, y, _) in enumerate(loader):
                for k, v in batch.items():
                    batch[k] = v.to(device)
                out = model(**batch, labels=y.to(device))
                all_logits.append(out.logits.detach().cpu().numpy())
                if bi % 100 == 0:
                    print(f"  batch {bi}/{len(loader)}", end="\r")
        lg = np.concatenate(all_logits, axis=0)
        accum += softmax(lg)
        del model
        torch.cuda.empty_cache()
        print(f"  done.")

    new_avg = accum / n_t  # (subset_N, 3)

    # Combine: 50/50 between old (already 8-teacher avg) and new (3-teacher avg)
    combined = 0.5 * sel_old + 0.5 * new_avg
    hard = combined.argmax(axis=-1)
    max_prob = combined.max(axis=-1)

    # Class distribution
    print("\n=== Combined pseudo-label distribution ===")
    for c in range(3):
        n = (hard == c).sum()
        n85 = ((hard == c) & (max_prob >= 0.85)).sum()
        n90 = ((hard == c) & (max_prob >= 0.90)).sum()
        print(f"  class {c}: total={n}  >=0.85={n85}  >=0.90={n90}")

    np.savez_compressed(str(out_npz),
                        probs=combined.astype(np.float32),
                        hard=hard.astype(np.int64),
                        max_prob=max_prob.astype(np.float32))
    print(f"Saved {out_npz}")

    with open(out_jsonl, "w", encoding="utf-8") as fo:
        for j, t in enumerate(sel_texts):
            fo.write(json.dumps({
                "id": f"pseudo_v3_{j}",
                "text": t,
                "soft_probs": combined[j].tolist(),
                "hard_label": int(hard[j]),
                "max_prob": float(max_prob[j]),
            }, ensure_ascii=False) + "\n")
    print(f"Saved {out_jsonl}")


if __name__ == "__main__":
    main()
