"""Fine-tune the DAPT'd DeBERTa-v3-large backbone on SemEval (3 seeds)
and save test_logits for inclusion in the stacking ensemble."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS_DIR = PROJECT_ROOT / "results"
DAPT_DIR = PROJECT_ROOT / "models" / "deberta_v3_large_dapt"

SEEDS = [0, 1, 42]


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def train_one(seed: int) -> Path:
    run_name = f"semeval_debertaV3_large_dapt_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[dapt seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--train_splits", "train,dev",
        "--dev_splits", "devtest",
        "--test_splits", "test",
        "--model", str(DAPT_DIR),
        "--max_length", "128",
        "--batch_size", "16",
        "--epochs", "6",
        "--lr", "7e-6",
        "--weight_decay", "0.01",
        "--warmup_ratio", "0.1",
        "--lr_scheduler", "cosine",
        "--grad_clip", "1.0",
        "--label_smoothing", "0.05",
        "--emoji_branch_source", "emoji",
        "--emoji_branch_fusion", "gate",
        "--append_emoji",
        "--append_max_items", "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_debertaL_dapt_seed{seed}"),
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
    print(f"[dapt seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR), env=env)
    return logits_npz


def main():
    paths = [train_one(s) for s in SEEDS]

    ref = None
    stacks = []
    for p in paths:
        d = np.load(str(p))
        stacks.append(softmax(d["logits"]))
        ref = d["labels"] if ref is None else ref
    stack = np.stack(stacks, axis=0)

    print("\n=== Per DeBERTa-DAPT seed ===")
    for p, pr in zip(paths, stack):
        preds = pr.argmax(axis=-1)
        print(f"  {p.stem:55s} acc={accuracy_score(ref, preds):.4f}  mf1={f1_score(ref, preds, average='macro'):.4f}")
    soft = stack.mean(axis=0).argmax(axis=-1)
    print(f"\n[DAPT only soft-vote] acc={accuracy_score(ref, soft):.4f}  mf1={f1_score(ref, soft, average='macro'):.4f}")


if __name__ == "__main__":
    main()
