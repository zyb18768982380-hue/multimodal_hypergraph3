"""Generate v4 pseudo-labels using current best base models.

V4 升级（vs v3）：
- 更多 NEW_TEACHERS（涵盖 SelfTrainV3 / RoBERTa-base / DeBERTa-base /
  DAPT-ST / DeBERTaL / BERTweet）
- 默认 top_n=200_000（比 v3 100k 多一倍）
- 默认 old/new = 0.30/0.70（让新 teacher 占主导，因为它们整体比旧 8-teacher
  weighted 集成更接近当前最佳 stacking）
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

# v4 teachers - 比 v3 多 + 更接近当前 47-model stacking
NEW_TEACHERS = [
    # 当前最强单模 family - SelfTrainV3 (sentlatest backbone, v3 pseudo trained)
    ("text_v2_sl_selftrain_v3_seed0",   "cardiffnlp/twitter-roberta-base-sentiment-latest"),
    ("text_v2_sl_selftrain_v3_seed1",   "cardiffnlp/twitter-roberta-base-sentiment-latest"),
    ("text_v2_sl_selftrain_v3_seed42",  "cardiffnlp/twitter-roberta-base-sentiment-latest"),
    # DAPT + selftrain - 与 sentlatest 异源
    ("text_v2_debertaL_dapt_st_s140_seed0",  "microsoft/deberta-v3-large"),
    # DAPT 原始
    ("text_v2_debertaL_dapt_seed0",     "microsoft/deberta-v3-large"),
    # DeBERTaL - 不同分布
    ("text_v2_debertaL_seed0",          "microsoft/deberta-v3-large"),
    # BERTweet
    ("text_v2_bertweet_seed1",          "vinai/bertweet-base"),
    # 新 backbone：roberta-base / deberta-v3-base
    ("text_v2_roberta_base_seed42",     "roberta-base"),
    ("text_v2_debertaV3_base_seed1337", "microsoft/deberta-v3-base"),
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
    if backbone == "microsoft/deberta-v3-large" and "dapt" in str(ckpt_dir).lower():
        local_dir = str(PROJECT_ROOT / "models" / "deberta_v3_large_dapt")
        tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True, use_fast=True)
        enc = AutoModel.from_pretrained(local_dir, local_files_only=True)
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
    ap.add_argument("--old_npz",   type=str, default=str(RESULTS_DIR / "pseudo_labels_pool_s140.npz"))
    ap.add_argument("--top_n", type=int, default=200000, help="take top-N by old conf to limit inference cost")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--out_tag", type=str, default="v4")
    ap.add_argument("--w_old", type=float, default=0.30, help="weight on old 8-teacher avg; new teachers get 1-w_old")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_npz = RESULTS_DIR / f"pseudo_labels_pool_{args.out_tag}.npz"
    out_jsonl = RESULTS_DIR / f"pseudo_labels_pool_{args.out_tag}.jsonl"

    print(f"Loading old pool from {args.old_npz} ...")
    old = np.load(args.old_npz)
    old_probs = old["probs"].astype(np.float64)
    N = old_probs.shape[0]
    old_max = old_probs.max(axis=-1)
    print(f"  old pool: N={N}, conf>=0.85 => {(old_max>=0.85).sum()}")

    texts: List[str] = []
    with open(args.old_jsonl, encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            texts.append(o["text"])
    assert len(texts) == N, f"jsonl rows {len(texts)} != npz rows {N}"

    idx = np.argsort(-old_max)[:args.top_n]
    idx.sort()
    sel_texts = [texts[i] for i in idx]
    sel_old = old_probs[idx]
    print(f"Subset selected: {len(sel_texts)} (conf range [{old_max[idx].min():.3f}, {old_max[idx].max():.3f}])")

    emoji_vocab = {"<PAD>": 0, "<UNK>": 1}
    accum = np.zeros((len(sel_texts), 3), dtype=np.float64)
    n_t = 0
    ds = TextDS(sel_texts)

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
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
        all_logits = []
        with torch.no_grad():
            for bi, (batch, y, _) in enumerate(loader):
                for k, v in batch.items():
                    batch[k] = v.to(device)
                out = model(**batch, labels=y.to(device))
                all_logits.append(out.logits.detach().cpu().numpy())
                if bi % 200 == 0:
                    print(f"  batch {bi}/{len(loader)}", end="\r")
        lg = np.concatenate(all_logits, axis=0)
        accum += softmax(lg)
        n_t += 1
        del model
        torch.cuda.empty_cache()
        print(f"  done. ({n_t} teachers so far)")

    if n_t == 0:
        print("No teacher succeeded; abort.")
        return
    new_avg = accum / n_t

    w_old = float(args.w_old)
    w_new = 1.0 - w_old
    combined = w_old * sel_old + w_new * new_avg
    hard = combined.argmax(axis=-1)
    max_prob = combined.max(axis=-1)

    print(f"\n=== v4 pseudo combine (w_old={w_old}, w_new={w_new}, n_new_teachers={n_t}) ===")
    for c in range(3):
        n = (hard == c).sum()
        n85 = ((hard == c) & (max_prob >= 0.85)).sum()
        n90 = ((hard == c) & (max_prob >= 0.90)).sum()
        n92 = ((hard == c) & (max_prob >= 0.92)).sum()
        print(f"  class {c}: total={n}  >=0.85={n85}  >=0.90={n90}  >=0.92={n92}")

    np.savez_compressed(str(out_npz),
                        probs=combined.astype(np.float32),
                        hard=hard.astype(np.int64),
                        max_prob=max_prob.astype(np.float32))
    print(f"Saved {out_npz}")

    with open(out_jsonl, "w", encoding="utf-8") as fo:
        for j, t in enumerate(sel_texts):
            fo.write(json.dumps({
                "id": f"pseudo_v4_{j}",
                "text": t,
                "soft_probs": combined[j].tolist(),
                "hard_label": int(hard[j]),
                "max_prob": float(max_prob[j]),
            }, ensure_ascii=False) + "\n")
    print(f"Saved {out_jsonl}")


if __name__ == "__main__":
    main()
