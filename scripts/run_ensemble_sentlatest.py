"""依次运行 D 配置（twitter-roberta-sentiment-latest + emoji gate）在多个 seed 下，然后做软/硬投票集成。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")

SEEDS = [0, 1, 2, 3, 42]
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def train_one(seed: int) -> Path:
    run_name = f"semeval_sentlatest_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[seed={seed}] logits already exist, skip training: {logits_npz}")
        return logits_npz

    cmd = [
        PY,
        "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--model", "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "--max_length", "128",
        "--batch_size", "32",
        "--epochs", "5",
        "--lr", "2e-5",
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
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_sentlatest_seed{seed}"),
        "--best_metric", "macro_f1",
        "--patience", "2",
        "--local_files_only",
        "--run_name", run_name,
        "--out_json", str(out_json),
        "--save_test_logits",
        "--seed", str(seed),
    ]
    print(f"[seed={seed}] launching training ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))
    return logits_npz


def ensemble(npz_paths: list[Path]) -> None:
    logits_list = []
    labels_ref = None
    for p in npz_paths:
        d = np.load(str(p))
        lg = d["logits"]
        lb = d["labels"]
        logits_list.append(lg)
        if labels_ref is None:
            labels_ref = lb
        else:
            assert np.array_equal(labels_ref, lb), f"labels mismatch in {p}"

    stacked = np.stack(logits_list, axis=0)  # [K, N, C]
    probs = softmax(stacked, axis=-1)

    # 单模型成绩
    print("\n=== Per-seed test metrics ===")
    for p, lg in zip(npz_paths, logits_list):
        preds = lg.argmax(axis=-1)
        acc = accuracy_score(labels_ref, preds)
        mf1 = f1_score(labels_ref, preds, average="macro")
        wf1 = f1_score(labels_ref, preds, average="weighted")
        print(f"  {p.stem:40s} acc={acc:.4f} macro_f1={mf1:.4f} weighted_f1={wf1:.4f}")

    # Soft voting
    soft_probs = probs.mean(axis=0)
    soft_preds = soft_probs.argmax(axis=-1)
    soft_acc = accuracy_score(labels_ref, soft_preds)
    soft_mf1 = f1_score(labels_ref, soft_preds, average="macro")
    soft_wf1 = f1_score(labels_ref, soft_preds, average="weighted")

    # Hard voting
    per_seed_preds = stacked.argmax(axis=-1)  # [K, N]
    hard_preds = []
    for j in range(per_seed_preds.shape[1]):
        counts = np.bincount(per_seed_preds[:, j], minlength=stacked.shape[-1])
        hard_preds.append(int(counts.argmax()))
    hard_preds = np.array(hard_preds)
    hard_acc = accuracy_score(labels_ref, hard_preds)
    hard_mf1 = f1_score(labels_ref, hard_preds, average="macro")
    hard_wf1 = f1_score(labels_ref, hard_preds, average="weighted")

    print("\n=== Ensemble (Soft voting, K={}) ===".format(len(npz_paths)))
    print(f"acc={soft_acc:.4f}  macro_f1={soft_mf1:.4f}  weighted_f1={soft_wf1:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(labels_ref, soft_preds))
    print(classification_report(labels_ref, soft_preds, digits=4, zero_division=0))

    print("\n=== Ensemble (Hard voting, K={}) ===".format(len(npz_paths)))
    print(f"acc={hard_acc:.4f}  macro_f1={hard_mf1:.4f}  weighted_f1={hard_wf1:.4f}")


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def main() -> None:
    npz_paths = []
    for s in SEEDS:
        npz_paths.append(train_one(s))
    ensemble(npz_paths)


if __name__ == "__main__":
    main()
