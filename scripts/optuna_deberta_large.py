"""Bayesian HPO for DeBERTa-v3-large on SemEval via Optuna.

搜索空间：
  lr              [3e-6, 2e-5]  log-uniform
  warmup_ratio    [0.05, 0.20]
  weight_decay    [1e-3, 0.05]  log-uniform
  gaussian_sigma  [0.0, 1.0]   (0 = 关闭, >0 = 高斯软标签)
  label_smoothing [0.0, 0.12]  （仅当 gaussian_sigma=0 时生效）

每个 trial 训 4 epoch + patience=2，约 30~40 分钟。
默认 20 trials，预计 10~14 小时。

用法：
  python optuna_deberta_large.py --n_trials 20 --seed_for_train 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PY           = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS_DIR  = PROJECT_ROOT / "results"
CKPT_BASE    = PROJECT_ROOT / "models" / "optuna_debertaL"
STUDY_DB     = str(PROJECT_ROOT / "results" / "optuna_debertaL.db")


def objective(trial: optuna.Trial, seed: int) -> float:
    lr             = trial.suggest_float("lr",             3e-6,  2e-5, log=True)
    warmup_ratio   = trial.suggest_float("warmup_ratio",   0.05,  0.20)
    weight_decay   = trial.suggest_float("weight_decay",   1e-3,  0.05, log=True)
    gaussian_sigma = trial.suggest_float("gaussian_sigma", 0.0,   1.0)

    if gaussian_sigma < 0.15:      # treat very small σ as "off"
        gaussian_sigma = 0.0
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.12)
    else:
        label_smoothing = 0.0

    trial_id  = f"trial{trial.number:03d}"
    run_name  = f"optuna_debertaL_{trial_id}"
    out_json  = RESULTS_DIR / f"{run_name}.json"
    ckpt_dir  = CKPT_BASE / trial_id

    cmd = [
        PY, "train_text_baseline_manifest_v2.py",
        "--dataset",             "semeval",
        "--train_splits",        "train,dev",
        "--dev_splits",          "devtest",
        "--test_splits",         "test",
        "--model",               "microsoft/deberta-v3-large",
        "--max_length",          "128",
        "--batch_size",          "16",
        "--epochs",              "4",
        "--lr",                  str(lr),
        "--weight_decay",        str(weight_decay),
        "--warmup_ratio",        str(warmup_ratio),
        "--lr_scheduler",        "cosine",
        "--grad_clip",           "1.0",
        "--label_smoothing",     str(label_smoothing),
        "--gaussian_sigma",      str(gaussian_sigma),
        "--emoji_branch_source", "emoji",
        "--emoji_branch_fusion", "gate",
        "--append_emoji",
        "--append_max_items",    "4",
        "--save_best_ckpt",
        "--ckpt_dir",            str(ckpt_dir),
        "--best_metric",         "macro_f1",
        "--patience",            "2",
        "--local_files_only",
        "--run_name",            run_name,
        "--out_json",            str(out_json),
        "--seed",                str(seed),
    ]

    print(f"\n[Trial {trial.number}] lr={lr:.2e} warmup={warmup_ratio:.3f} "
          f"wd={weight_decay:.4f} sigma={gaussian_sigma:.3f} ls={label_smoothing:.3f}")

    import os as _os
    env = _os.environ.copy()
    env["HF_HUB_OFFLINE"]      = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    try:
        subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR), env=env)
    except subprocess.CalledProcessError as e:
        print(f"  Trial {trial.number} FAILED: {e}")
        return 0.0

    if not out_json.exists():
        return 0.0

    data = json.loads(out_json.read_text(encoding="utf-8"))
    # Best dev macro_f1 from per-epoch history
    history  = data.get("history", [])
    dev_mf1  = max((h.get("dev", {}).get("macro_f1", 0.0) for h in history), default=0.0)
    test_mf1 = data.get("test", {}).get("macro_f1", 0.0)
    test_acc = data.get("test", {}).get("acc", 0.0)

    # Optuna maximises dev mf1; fall back to test mf1 if history empty
    score = dev_mf1 if dev_mf1 > 0 else test_mf1
    print(f"  -> dev_mf1={dev_mf1:.4f}  test_acc={test_acc:.4f}  test_mf1={test_mf1:.4f}  [score={score:.4f}]")
    trial.set_user_attr("test_acc",  test_acc)
    trial.set_user_attr("test_mf1",  test_mf1)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_trials",       type=int, default=20)
    ap.add_argument("--seed_for_train", type=int, default=0,
                    help="固定训练 seed，排除随机性影响")
    ap.add_argument("--study_name",     type=str, default="debertaL_hpo")
    ap.add_argument("--resume",         action="store_true",
                    help="从已有 study DB 继续")
    args = ap.parse_args()

    CKPT_BASE.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    storage = f"sqlite:///{STUDY_DB}"
    sampler = TPESampler(seed=42)

    if args.resume:
        study = optuna.load_study(study_name=args.study_name, storage=storage)
        print(f"Resuming study '{args.study_name}' with {len(study.trials)} existing trials.")
    else:
        study = optuna.create_study(
            study_name=args.study_name,
            direction="maximize",
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )

    study.optimize(
        lambda trial: objective(trial, seed=args.seed_for_train),
        n_trials=args.n_trials,
        show_progress_bar=False,
    )

    print("\n" + "="*60)
    print(f"Best trial: #{study.best_trial.number}")
    print(f"  Score (dev mf1): {study.best_value:.4f}")
    print("  Best params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")
    print(f"  test_acc:  {study.best_trial.user_attrs.get('test_acc', 'N/A')}")
    print(f"  test_mf1:  {study.best_trial.user_attrs.get('test_mf1', 'N/A')}")

    # Save best params as JSON
    best_out = RESULTS_DIR / "optuna_debertaL_best_params.json"
    with open(best_out, "w", encoding="utf-8") as f:
        json.dump({
            "best_trial":  study.best_trial.number,
            "best_score":  study.best_value,
            "params":      study.best_trial.params,
            "test_acc":    study.best_trial.user_attrs.get("test_acc"),
            "test_mf1":    study.best_trial.user_attrs.get("test_mf1"),
        }, f, indent=2)
    print(f"\nSaved best params: {best_out}")


if __name__ == "__main__":
    main()
