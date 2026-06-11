"""
Train new backbone models (roberta-base, deberta-v3-base) x3 seeds each
to add diversity to the stacking ensemble.
"""
import os, sys, subprocess, json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PY = sys.executable

BACKBONES = [
    {
        "name": "roberta-base",
        "model": "roberta-base",
        "tag": "roberta_base",
        "batch_size": "32",
        "lr": "2e-5",
        "epochs": "5",
        "warmup_ratio": "0.06",
        "label_smoothing": "0.05",
        "max_length": "128",
    },
    {
        "name": "deberta-v3-base",
        "model": "microsoft/deberta-v3-base",
        "tag": "debertaV3_base",
        "batch_size": "16",
        "lr": "1e-5",
        "epochs": "6",
        "warmup_ratio": "0.1",
        "label_smoothing": "0.05",
        "max_length": "128",
    },
]

SEEDS = [42, 1337, 2024]


def train_one(backbone: dict, seed: int) -> Path:
    tag = backbone["tag"]
    run_name = f"semeval_{tag}_seed{seed}"
    out_json = RESULTS_DIR / f"{run_name}.json"
    logits_npz = RESULTS_DIR / f"{run_name}.test_logits.npz"
    if logits_npz.exists():
        print(f"[{tag} seed={seed}] skip: {logits_npz}")
        return logits_npz

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset", "semeval",
        "--train_splits", "train,dev",
        "--dev_splits", "devtest",
        "--test_splits", "test",
        "--model", backbone["model"],
        "--max_length", backbone["max_length"],
        "--batch_size", backbone["batch_size"],
        "--epochs", backbone["epochs"],
        "--lr", backbone["lr"],
        "--weight_decay", "0.01",
        "--warmup_ratio", backbone["warmup_ratio"],
        "--lr_scheduler", "cosine",
        "--grad_clip", "1.0",
        "--label_smoothing", backbone["label_smoothing"],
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

    # Print metrics
    if out_json.exists():
        metrics = json.loads(out_json.read_text())
        acc = float(metrics.get('test_acc', 0))
        mf1 = float(metrics.get('test_macro_f1', 0))
        print(f"  -> acc={acc:.4f}  macro_f1={mf1:.4f}")
    return logits_npz


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="all",
                    choices=["all", "roberta_base", "debertaV3_base"])
    args = ap.parse_args()

    for bb in BACKBONES:
        if args.backbone != "all" and bb["tag"] != args.backbone:
            continue
        print(f"\n{'='*60}")
        print(f"  Training backbone: {bb['name']} ({bb['tag']})")
        print(f"{'='*60}")
        for seed in SEEDS:
            train_one(bb, seed)


if __name__ == "__main__":
    main()
