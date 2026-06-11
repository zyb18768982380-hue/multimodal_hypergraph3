"""DeBERTa-v3-large + R-Drop + FGM 对抗训练，3 seeds"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SCRIPT_DIR  = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY          = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS_DIR = PROJECT_ROOT / "results"

SEEDS = [0, 1, 42]


def train_one(seed: int) -> Path:
    run_name   = f"semeval_debertaV3_large_rdfgm_seed{seed}"
    out_json   = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[debertaL_rdfgm seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset",            "semeval",
        "--train_splits",       "train,dev",
        "--dev_splits",         "devtest",
        "--test_splits",        "test",
        "--model",              "microsoft/deberta-v3-large",
        "--max_length",         "128",
        "--batch_size",         "8",        # R-Drop doubles memory → halve batch
        "--epochs",             "6",
        "--lr",                 "7e-6",
        "--weight_decay",       "0.01",
        "--warmup_ratio",       "0.10",
        "--lr_scheduler",       "cosine",
        "--grad_clip",          "1.0",
        "--label_smoothing",    "0.05",
        "--rdrop_alpha",        "0.5",
        "--fgm_eps",            "0.5",
        "--emoji_branch_source","emoji",
        "--emoji_branch_fusion","gate",
        "--append_emoji",
        "--append_max_items",   "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir",   str(PROJECT_ROOT / "models" / f"text_v2_debertaL_rdfgm_seed{seed}"),
        "--best_metric","macro_f1",
        "--patience",   "3",
        "--local_files_only",
        "--run_name",   run_name,
        "--out_json",   str(out_json),
        "--save_test_logits",
        "--seed",       str(seed),
    ]
    print(f"[debertaL_rdfgm seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))
    return logits_npz


def main():
    for seed in SEEDS:
        p = train_one(seed)
        if p.exists():
            d = np.load(str(p))
            lg, lb = d["logits"], d["labels"]
            probs = np.exp(lg) / np.exp(lg).sum(axis=-1, keepdims=True)
            preds = probs.argmax(axis=-1)
            acc = accuracy_score(lb, preds)
            mf1 = f1_score(lb, preds, average="macro")
            try:
                js = json.load(open(str(RESULTS_DIR / f"semeval_debertaV3_large_rdfgm_seed{seed}.json")))
                acc = js["test"]["acc"]; mf1 = js["test"]["macro_f1"]
            except Exception:
                pass
            print(f"  seed={seed}  acc={acc:.4f}  mf1={mf1:.4f}")


if __name__ == "__main__":
    main()
