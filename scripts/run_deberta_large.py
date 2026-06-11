"""DeBERTa-v3-large 在 SemEval 上训练：3 seeds，配合之前 ensemble 查看增益"""
from __future__ import annotations

import subprocess
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS_DIR = PROJECT_ROOT / "results"

SEEDS = [0, 1, 42]


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def train_one(seed: int) -> Path:
    run_name = f"semeval_debertaV3_large_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[debertaL seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--train_splits", "train,dev",
        "--dev_splits", "devtest",
        "--test_splits", "test",
        "--model", "microsoft/deberta-v3-large",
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
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_debertaL_seed{seed}"),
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
    print(f"[debertaL seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR), env=env)
    return logits_npz


def load_logits(p):
    d = np.load(str(p))
    return d["logits"], d["labels"]


def report(name, probs_stack, labels):
    soft = probs_stack.mean(axis=0).argmax(axis=-1)
    acc = accuracy_score(labels, soft)
    mf1 = f1_score(labels, soft, average="macro")
    wf1 = f1_score(labels, soft, average="weighted")
    print(f"\n=== {name} (K={probs_stack.shape[0]}) ===")
    print(f"acc={acc:.4f}  macro_f1={mf1:.4f}  weighted_f1={wf1:.4f}")


def main():
    deb_paths = [train_one(s) for s in SEEDS]

    ref = None
    def load_set(paths):
        nonlocal ref
        probs = []
        for p in paths:
            lg, lb = load_logits(p)
            probs.append(softmax(lg))
            ref = lb if ref is None else ref
            assert np.array_equal(ref, lb)
        return np.stack(probs, axis=0)

    deb_stack = load_set(deb_paths)
    rd_paths = [RESULTS_DIR / f"semeval_sentlatest_rdfgm_seed{s}.test_logits.npz" for s in [0, 1, 42]]
    dm_paths = [RESULTS_DIR / f"semeval_sentlatest_devmerged_seed{s}.test_logits.npz" for s in [0, 1, 2, 3, 42]]
    long_paths = [RESULTS_DIR / f"semeval_sentlatest_long_seed{s}.test_logits.npz" for s in [0, 1, 2, 3, 42]]
    short_paths = [RESULTS_DIR / f"semeval_sentlatest_seed{s}.test_logits.npz" for s in [0, 1, 2, 3, 42]]
    bw_paths = [RESULTS_DIR / f"semeval_bertweet_seed{s}.test_logits.npz" for s in [0, 1, 42]]

    rd_stack = load_set(rd_paths)
    dm_stack = load_set(dm_paths)
    long_stack = load_set(long_paths)
    short_stack = load_set(short_paths)
    bw_stack = load_set(bw_paths)

    print("=== Per DeBERTa-large model accuracy ===")
    for p, pr in zip(deb_paths, deb_stack):
        preds = pr.argmax(axis=-1)
        print(f"  {p.stem:55s} acc={accuracy_score(ref,preds):.4f}  mf1={f1_score(ref,preds,average='macro'):.4f}")

    report("DeBERTa-large only", deb_stack, ref)
    report("DeBERTa-L + RDFGM + DM", np.concatenate([deb_stack, rd_stack, dm_stack], axis=0), ref)
    full = np.concatenate([deb_stack, rd_stack, dm_stack, long_stack, short_stack, bw_stack], axis=0)
    report("Full mix w/ DeBERTa-L", full, ref)


if __name__ == "__main__":
    main()
