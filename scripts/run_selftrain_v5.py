"""V5 self-training: 在 manifest_selftrain_v5.jsonl 上训练学生。

V5 策略：
- 专注最强 2 个 backbone（sentlatest × 3 seeds + DeBERTa-large × 3 seeds）
- 配合 v5 pseudo-labels（v4 base + debertaL_rdfgm teacher 修正）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR  = PROJECT_ROOT / "results"
MANIFEST_V5  = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest_selftrain_v5.jsonl"
PY           = sys.executable

BACKBONES = [
    # (tag, model_id, batch_size, lr, epochs, warmup_ratio, label_smoothing, max_length)
    ("sentlatest_v5", "cardiffnlp/twitter-roberta-base-sentiment-latest", "32", "1e-5", "4", "0.06", "0.05", "128"),
    ("debertaL_v5",   "microsoft/deberta-v3-large",                       "8",  "7e-6", "4", "0.10", "0.05", "128"),
]
SEEDS = [0, 1, 42]


def train_one(tag, model_id, batch_size, lr, epochs, warmup_ratio,
              label_smoothing, max_length, seed: int) -> Path:
    run_name   = f"semeval_{tag}_seed{seed}"
    out_json   = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[{tag} seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset",              "semeval",
        "--manifest",             str(MANIFEST_V5),
        "--train_splits",         "train,dev,pseudo",
        "--dev_splits",           "devtest",
        "--test_splits",          "test",
        "--model",                model_id,
        "--max_length",           max_length,
        "--batch_size",           batch_size,
        "--epochs",               epochs,
        "--lr",                   lr,
        "--weight_decay",         "0.01",
        "--warmup_ratio",         warmup_ratio,
        "--lr_scheduler",         "cosine",
        "--grad_clip",            "1.0",
        "--label_smoothing",      label_smoothing,
        "--emoji_branch_source",  "emoji",
        "--emoji_branch_fusion",  "gate",
        "--append_emoji",
        "--append_max_items",     "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir",   str(PROJECT_ROOT / "models" / f"text_v2_{tag}_seed{seed}"),
        "--best_metric","macro_f1",
        "--patience",   "2",
        "--local_files_only",
        "--run_name",   run_name,
        "--out_json",   str(out_json),
        "--save_test_logits",
        "--seed",       str(seed),
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"]      = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    print(f"[{tag} seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR), env=env)

    if out_json.exists():
        try:
            t = json.loads(out_json.read_text(encoding="utf-8")).get("test", {})
            if t:
                print(f"  -> acc={t.get('acc',0):.4f}  mf1={t.get('macro_f1',0):.4f}")
        except Exception as e:
            print(f"  metric parse: {e}")
    return logits_npz


def main():
    if not MANIFEST_V5.exists():
        print(f"ERROR: {MANIFEST_V5} not found.")
        print("Run gen_pseudo_v5.py then build_selftrain_manifest.py --pseudo_jsonl pseudo_labels_pool_v5.jsonl --out_manifest manifest_selftrain_v5.jsonl")
        sys.exit(1)

    for spec in BACKBONES:
        tag = spec[0]
        print(f"\n{'='*60}\n  Training backbone: {tag}\n{'='*60}")
        for seed in SEEDS:
            train_one(*spec, seed=seed)

    print("\n=== V5 Student Results ===")
    for spec in BACKBONES:
        tag = spec[0]
        for seed in SEEDS:
            jf = RESULTS_DIR / f"semeval_{tag}_seed{seed}.json"
            if jf.exists():
                try:
                    t = json.loads(jf.read_text(encoding="utf-8")).get("test", {})
                    print(f"  {tag}_seed{seed}: acc={t.get('acc',0):.4f}  mf1={t.get('macro_f1',0):.4f}")
                except Exception:
                    pass


if __name__ == "__main__":
    main()
