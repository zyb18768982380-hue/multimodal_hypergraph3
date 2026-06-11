"""混合 backbone ensemble: BERTweet (3 seeds) + sentiment-latest (5 seeds, 已存在)"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS_DIR = PROJECT_ROOT / "results"

BERTWEET_SEEDS = [0, 1, 42]
SENTLATEST_SEEDS = [0, 1, 2, 3, 42]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def train_bertweet(seed: int) -> Path:
    run_name = f"semeval_bertweet_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[bertweet seed={seed}] logits exist, skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--model", "vinai/bertweet-base",
        "--max_length", "128",
        "--batch_size", "16",
        "--epochs", "10",
        "--lr", "1e-5",
        "--weight_decay", "0.01",
        "--warmup_ratio", "0.06",
        "--lr_scheduler", "cosine",
        "--grad_clip", "1.0",
        "--label_smoothing", "0.1",
        "--emoji_branch_source", "emoji",
        "--emoji_branch_fusion", "gate",
        "--append_emoji",
        "--append_max_items", "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_bertweet_seed{seed}"),
        "--best_metric", "macro_f1",
        "--patience", "3",
        "--local_files_only",
        "--run_name", run_name,
        "--out_json", str(out_json),
        "--save_test_logits",
        "--seed", str(seed),
    ]
    print(f"[bertweet seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))
    return logits_npz


def load_logits(p: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(str(p))
    return d["logits"], d["labels"]


def report_ensemble(name: str, probs_stack: np.ndarray, labels: np.ndarray) -> None:
    soft = probs_stack.mean(axis=0).argmax(axis=-1)
    acc = accuracy_score(labels, soft)
    mf1 = f1_score(labels, soft, average="macro")
    wf1 = f1_score(labels, soft, average="weighted")
    print(f"\n=== {name} (K={probs_stack.shape[0]}) ===")
    print(f"acc={acc:.4f}  macro_f1={mf1:.4f}  weighted_f1={wf1:.4f}")
    print(confusion_matrix(labels, soft))
    print(classification_report(labels, soft, digits=4, zero_division=0))


def main() -> None:
    bertweet_paths = [train_bertweet(s) for s in BERTWEET_SEEDS]
    sentlatest_paths = [RESULTS_DIR / f"semeval_sentlatest_seed{s}.test_logits.npz" for s in SENTLATEST_SEEDS]
    for p in sentlatest_paths:
        assert p.exists(), f"missing: {p}"

    bw_probs, ref_labels = [], None
    for p in bertweet_paths:
        lg, lb = load_logits(p)
        bw_probs.append(softmax(lg))
        ref_labels = lb if ref_labels is None else ref_labels
        assert np.array_equal(ref_labels, lb)

    sl_probs = []
    for p in sentlatest_paths:
        lg, lb = load_logits(p)
        sl_probs.append(softmax(lg))
        assert np.array_equal(ref_labels, lb)

    bw_stack = np.stack(bw_probs, axis=0)
    sl_stack = np.stack(sl_probs, axis=0)

    print("=== Per-model accuracy ===")
    for tag, paths, stack in [("bertweet", bertweet_paths, bw_stack), ("sentlatest", sentlatest_paths, sl_stack)]:
        for p, pr in zip(paths, stack):
            preds = pr.argmax(axis=-1)
            print(f"  {tag:11s} {p.stem:42s} acc={accuracy_score(ref_labels, preds):.4f}")

    report_ensemble("BERTweet only soft-voting", bw_stack, ref_labels)
    report_ensemble("Sentiment-latest only soft-voting", sl_stack, ref_labels)

    # Mixed: equal-weight per model
    mix_stack = np.concatenate([bw_stack, sl_stack], axis=0)
    report_ensemble("Mixed equal-weight soft-voting", mix_stack, ref_labels)

    # Mixed: equal-weight per backbone (50/50)
    bw_mean = bw_stack.mean(axis=0, keepdims=True)
    sl_mean = sl_stack.mean(axis=0, keepdims=True)
    backbone_stack = np.concatenate([bw_mean, sl_mean], axis=0)
    report_ensemble("Mixed 50/50 backbone-weighted", backbone_stack, ref_labels)


if __name__ == "__main__":
    main()
