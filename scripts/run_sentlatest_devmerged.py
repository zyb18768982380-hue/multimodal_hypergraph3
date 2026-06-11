"""dev+train 联合训练：--train_splits train,dev，保留 devtest 做 early-stop，5 seeds"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS_DIR = PROJECT_ROOT / "results"

SEEDS = [0, 1, 2, 3, 42]


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def train_one(seed: int) -> Path:
    run_name = f"semeval_sentlatest_devmerged_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[devmerged seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--train_splits", "train,dev",
        "--dev_splits", "devtest",
        "--test_splits", "test",
        "--model", "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "--max_length", "128",
        "--batch_size", "32",
        "--epochs", "8",
        "--lr", "1e-5",
        "--weight_decay", "0.01",
        "--warmup_ratio", "0.06",
        "--lr_scheduler", "cosine",
        "--grad_clip", "1.0",
        "--label_smoothing", "0.05",
        "--emoji_branch_source", "emoji",
        "--emoji_branch_fusion", "gate",
        "--append_emoji",
        "--append_max_items", "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_sl_devmerged_seed{seed}"),
        "--best_metric", "macro_f1",
        "--patience", "3",
        "--local_files_only",
        "--run_name", run_name,
        "--out_json", str(out_json),
        "--save_test_logits",
        "--seed", str(seed),
    ]
    print(f"[devmerged seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))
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
    print(confusion_matrix(labels, soft))
    print(classification_report(labels, soft, digits=4, zero_division=0))
    return acc


def main():
    dm_paths = [train_one(s) for s in SEEDS]
    long_paths = [RESULTS_DIR / f"semeval_sentlatest_long_seed{s}.test_logits.npz" for s in SEEDS]
    short_paths = [RESULTS_DIR / f"semeval_sentlatest_seed{s}.test_logits.npz" for s in SEEDS]
    bw_paths = [RESULTS_DIR / f"semeval_bertweet_seed{s}.test_logits.npz" for s in [0, 1, 42]]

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

    dm_stack = load_set(dm_paths)
    long_stack = load_set(long_paths)
    short_stack = load_set(short_paths)
    bw_stack = load_set(bw_paths) if all(p.exists() for p in bw_paths) else None

    print("=== Per-model accuracy (dev-merged) ===")
    for p, pr in zip(dm_paths, dm_stack):
        preds = pr.argmax(axis=-1)
        print(f"  {p.stem:55s} acc={accuracy_score(ref,preds):.4f}  mf1={f1_score(ref,preds,average='macro'):.4f}")

    report("Dev-merged only", dm_stack, ref)
    report("DM + long", np.concatenate([dm_stack, long_stack], axis=0), ref)
    report("DM + long + short", np.concatenate([dm_stack, long_stack, short_stack], axis=0), ref)
    if bw_stack is not None:
        full = np.concatenate([dm_stack, long_stack, short_stack, bw_stack], axis=0)
        report("Full mix (DM + long + short + BERTweet)", full, ref)


if __name__ == "__main__":
    main()
