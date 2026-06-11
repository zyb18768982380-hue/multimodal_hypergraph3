"""Generate v5 pseudo-labels.

V5 升级（vs v4）：
- 在 v4 combined prob 基础上，加入 6 个强 teacher 修正：
  debertaL_seed0/1/42 + debertaLlong_seed0/1/42
- 默认 w_old=0.40 / w_new=0.60，让更强 teacher 主导
- 使用相同 top-200k 池
"""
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

SCRIPT_DIR  = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from manifest_text_dataset import build_text_collate_fn
from train_text_baseline_manifest_v2 import TextAuxFusionClassifier

PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR  = PROJECT_ROOT / "results"
CKPT_ROOT    = PROJECT_ROOT / "models"
CACHE_DIR    = PROJECT_ROOT / "hf_cache"

os.environ["HF_HUB_OFFLINE"]      = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# v5 NEW teachers: standard debertaL × 3 + debertaLlong × 3
NEW_TEACHERS = [
    ("text_v2_debertaL_seed0",      "microsoft/deberta-v3-large"),
    ("text_v2_debertaL_seed1",      "microsoft/deberta-v3-large"),
    ("text_v2_debertaL_seed42",     "microsoft/deberta-v3-large"),
    ("text_v2_debertaLlong_seed0",  "microsoft/deberta-v3-large"),
    ("text_v2_debertaLlong_seed1",  "microsoft/deberta-v3-large"),
    ("text_v2_debertaLlong_seed42", "microsoft/deberta-v3-large"),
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
    sd  = obj["model_state_dict"]
    a   = obj["args"]

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(backbone, cache_dir=str(CACHE_DIR), local_files_only=True, use_fast=True)
    enc = AutoModel.from_pretrained(backbone, cache_dir=str(CACHE_DIR), local_files_only=True)
    if "<EMOJI>" not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": ["<EMOJI>"]})
    enc = enc.to(dtype=torch.float32)
    if len(tok) != enc.get_input_embeddings().num_embeddings:
        enc.resize_token_embeddings(len(tok))

    aux_w = sd["aux_emb.weight"]
    model = TextAuxFusionClassifier(
        text_encoder=enc, num_labels=3,
        aux_vocab_size=int(aux_w.shape[0]), aux_pad_id=0,
        aux_emb_dim=int(aux_w.shape[1]),
        fusion=str(a.get("emoji_branch_fusion", "gate")),
        aux_source=str(a.get("emoji_branch_source", "emoji")),
    )
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4_jsonl", type=str,
                    default=str(RESULTS_DIR / "pseudo_labels_pool_v4.jsonl"))
    ap.add_argument("--v4_npz",   type=str,
                    default=str(RESULTS_DIR / "pseudo_labels_pool_v4.npz"))
    ap.add_argument("--batch_size",  type=int,   default=48)
    ap.add_argument("--max_length",  type=int,   default=128)
    ap.add_argument("--out_tag",     type=str,   default="v5")
    ap.add_argument("--w_old",       type=float, default=0.40,
                    help="weight on v4 combined probs; new debertaL/long teachers get 1-w_old")
    args = ap.parse_args()

    device  = "cuda" if torch.cuda.is_available() else "cpu"
    out_npz   = RESULTS_DIR / f"pseudo_labels_pool_{args.out_tag}.npz"
    out_jsonl = RESULTS_DIR / f"pseudo_labels_pool_{args.out_tag}.jsonl"

    # Load v4 pool as base
    print(f"Loading v4 pool from {args.v4_npz} ...")
    v4_data  = np.load(args.v4_npz)
    v4_probs = v4_data["probs"].astype(np.float64)  # (N, 3)
    N = v4_probs.shape[0]
    print(f"  v4 pool: N={N}")

    texts: List[str] = []
    with open(args.v4_jsonl, encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            texts.append(o["text"])
    assert len(texts) == N, f"jsonl rows {len(texts)} != npz rows {N}"

    # Run new teachers on the same pool
    emoji_vocab = {"<PAD>": 0, "<UNK>": 1}
    accum = np.zeros((N, 3), dtype=np.float64)
    n_t   = 0
    ds    = TextDS(texts)

    for i, (ckpt_name, backbone) in enumerate(NEW_TEACHERS):
        ckpt_dir = CKPT_ROOT / ckpt_name
        print(f"\n[{i+1}/{len(NEW_TEACHERS)}] {ckpt_name}")
        if not ckpt_dir.exists():
            print(f"  MISSING: {ckpt_dir}; SKIP")
            continue
        try:
            model, tok = load_one(ckpt_dir, backbone, device)
        except Exception as e:
            print(f"  load failed: {e}; SKIP")
            continue

        collate = build_text_collate_fn(
            tok, max_length=args.max_length, include_extra=False,
            emoji_vocab=emoji_vocab, emoticon_vocab=None,
            emoji_max_len=8, emoticon_max_len=0, image_processor=None,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate)
        all_logits = []
        with torch.no_grad():
            for bi, (batch, y, _) in enumerate(loader):
                for k, v in batch.items():
                    batch[k] = v.to(device)
                out = model(**batch, labels=y.to(device))
                all_logits.append(out.logits.detach().cpu().numpy())
                if bi % 200 == 0:
                    print(f"  batch {bi}/{len(loader)}", end="\r")
        lg    = np.concatenate(all_logits, axis=0)
        accum += softmax(lg)
        n_t   += 1
        del model
        torch.cuda.empty_cache()
        print(f"  done. ({n_t} teachers so far)")

    if n_t == 0:
        print("No new teacher succeeded; abort.")
        return

    new_avg  = accum / n_t
    w_old    = float(args.w_old)
    w_new    = 1.0 - w_old
    combined = w_old * v4_probs + w_new * new_avg
    hard     = combined.argmax(axis=-1)
    max_prob = combined.max(axis=-1)

    print(f"\n=== v5 pseudo combine (w_old={w_old}, w_new={w_new}, n_new_teachers={n_t}) ===")
    for c in range(3):
        n   = (hard == c).sum()
        n90 = ((hard == c) & (max_prob >= 0.90)).sum()
        n92 = ((hard == c) & (max_prob >= 0.92)).sum()
        print(f"  class {c}: total={n}  >=0.90={n90}  >=0.92={n92}")

    np.savez_compressed(str(out_npz),
                        probs=combined.astype(np.float32),
                        hard=hard.astype(np.int64),
                        max_prob=max_prob.astype(np.float32))
    print(f"Saved {out_npz}")

    with open(out_jsonl, "w", encoding="utf-8") as fo:
        for j, t in enumerate(texts):
            fo.write(json.dumps({
                "id":          f"pseudo_v5_{j}",
                "text":        t,
                "soft_probs":  combined[j].tolist(),
                "hard_label":  int(hard[j]),
                "max_prob":    float(max_prob[j]),
            }, ensure_ascii=False) + "\n")
    print(f"Saved {out_jsonl}")


if __name__ == "__main__":
    main()
