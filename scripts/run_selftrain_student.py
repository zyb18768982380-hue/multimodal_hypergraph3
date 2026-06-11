"""自训练 student：在 real (train+dev) + pseudo 混合数据上训练，评估 devtest + test"""
from __future__ import annotations

import argparse
import os
import subprocess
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


def train_one(seed: int, manifest: Path, tag: str) -> Path:
    run_name = f"semeval_sentlatest_selftrain{tag}_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[selftrain seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--manifest", str(manifest),
        "--train_splits", "train,dev,pseudo",
        "--dev_splits", "devtest",
        "--test_splits", "test",
        "--model", "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "--max_length", "128",
        "--batch_size", "32",
        "--epochs", "4",
        "--lr", "1e-5",
        "--weight_decay", "0.01",
        "--warmup_ratio", "0.06",
        "--lr_scheduler", "cosine",
        "--grad_clip", "1.0",
        "--label_smoothing", "0.0",
        "--emoji_branch_source", "emoji",
        "--emoji_branch_fusion", "gate",
        "--append_emoji",
        "--append_max_items", "4",
        "--progress",
        "--save_best_ckpt",
        "--ckpt_dir", str(PROJECT_ROOT / "models" / f"text_v2_sl_selftrain{tag}_seed{seed}"),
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
    print(f"[selftrain seed={seed}] launching ...")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR), env=env)
    return logits_npz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest_selftrain.jsonl"))
    ap.add_argument("--tag", type=str, default="", help="appended to run names, e.g. _s140")
    args = ap.parse_args()
    manifest = Path(args.manifest)
    tag = args.tag
    paths = [train_one(s, manifest, tag) for s in SEEDS]

    ref = None
    probs = []
    for p in paths:
        d = np.load(str(p))
        probs.append(softmax(d["logits"]))
        ref = d["labels"] if ref is None else ref
    st_stack = np.stack(probs, axis=0)

    print("\n=== Per self-train model ===")
    for p, pr in zip(paths, st_stack):
        preds = pr.argmax(axis=-1)
        print(f"  {p.stem:55s} acc={accuracy_score(ref, preds):.4f}  mf1={f1_score(ref, preds, average='macro'):.4f}")

    avg = st_stack.mean(axis=0).argmax(axis=-1)
    print(f"\n=== Self-train uniform 3-seed ensemble ===")
    print(f"acc={accuracy_score(ref, avg):.4f}  mf1={f1_score(ref, avg, average='macro'):.4f}")


if __name__ == "__main__":
    main()
