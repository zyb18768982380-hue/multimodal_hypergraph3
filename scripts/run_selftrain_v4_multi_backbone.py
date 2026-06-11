"""V4 self-training: 在 manifest_selftrain_v4.jsonl 上训练多 backbone 学生。

每个 backbone 训 3 seeds：
- sentlatest (twitter-roberta-base-sentiment-latest)
- BERTweet (vinai/bertweet-base)
- DeBERTa-v3-large
- RoBERTa-base
- DeBERTa-v3-base
"""
from __future__ import annotations

import os
import sys
import json
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest_selftrain_v4.jsonl"
PY = sys.executable

# (tag, model_id_or_path, batch_size, lr, epochs, lr_scheduler, label_smoothing, max_length)
BACKBONES = [
    ("sentlatest_v4",     "cardiffnlp/twitter-roberta-base-sentiment-latest", "32", "1e-5", "4", "0.06", "0.0",  "128"),
    ("bertweet_v4",       "vinai/bertweet-base",                              "32", "1e-5", "4", "0.06", "0.0",  "128"),
    ("debertaL_v4",       "microsoft/deberta-v3-large",                       "8",  "7e-6", "4", "0.10", "0.05", "128"),
    ("robertaBase_v4",    "roberta-base",                                     "32", "2e-5", "4", "0.06", "0.05", "128"),
    ("debertaV3Base_v4",  "microsoft/deberta-v3-base",                        "16", "1e-5", "4", "0.10", "0.05", "128"),
]
SEEDS = [0, 1, 42]


def train_one(tag: str, model_id: str, batch_size: str, lr: str, epochs: str,
              warmup_ratio: str, label_smoothing: str, max_length: str, seed: int) -> Path:
    run_name = f"semeval_{tag}_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[{tag} seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--manifest", str(MANIFEST),
        "--train_splits", "train,dev,pseudo",
        "--dev_splits", "devtest",
        "--test_splits", "test",
        "--model", model_id,
        "--max_length", max_length,
        "--batch_size", batch_size,
        "--epochs", epochs,
        "--lr", lr,
        "--weight_decay", "0.01",
        "--warmup_ratio", warmup_ratio,
        "--lr_scheduler", "cosine",
        "--grad_clip", "1.0",
        "--label_smoothing", label_smoothing,
        "--emoji_branch_source", "emoji",
        "--emoji_branch_fusion", "gate",
        "--append_emoji",
        "--append_max_items", "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_{tag}_seed{seed}"),
        "--best_metric", "macro_f1",
        "--patience", "2",
        "--local_files_only",
        "--run_name", run_name,
        "--out_json", str(out_json),
        "--save_test_logits",
        "--seed", str(seed),
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    print(f"[{tag} seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR), env=env)

    if out_json.exists():
        try:
            m = json.loads(out_json.read_text(encoding="utf-8"))
            t = m.get("test", {})
            if t:
                print(f"  -> acc={t.get('acc', 0):.4f}  mf1={t.get('macro_f1', 0):.4f}")
        except Exception as e:
            print(f"  metric parse failed: {e}")
    return logits_npz


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="all",
                    help="comma-separated tags to run, or 'all'")
    args = ap.parse_args()

    tags_filter = None if args.backbone == "all" else set(t.strip() for t in args.backbone.split(","))

    if not MANIFEST.exists():
        print(f"ERROR: manifest not found: {MANIFEST}")
        print("Please run build_selftrain_manifest.py with --pseudo_jsonl pseudo_labels_pool_v4.jsonl --out_manifest manifest_selftrain_v4.jsonl first.")
        sys.exit(1)

    for spec in BACKBONES:
        tag = spec[0]
        if tags_filter is not None and tag not in tags_filter:
            continue
        print(f"\n{'='*60}\n  Training backbone: {tag}\n{'='*60}")
        for seed in SEEDS:
            train_one(*spec, seed=seed)


if __name__ == "__main__":
    main()
