"""用 scipy 搜索集成权重（per-model），以 5-fold CV 报告无偏估计。

两步：
1) 定义 24 个模型的 probs stack (K, N, C)
2) 对"macro-F1"作为目标，使用 SLSQP 在 simplex 约束 (w_i >= 0, sum w = 1) 下搜索
3) 5-fold CV：4 折上搜索权重，1 折上评估，取平均
4) 对比同权重（avg）与最优权重性能差
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def load_probs(paths: List[Path]) -> tuple[np.ndarray, np.ndarray]:
    probs = []
    labels = None
    for p in paths:
        d = np.load(str(p))
        lg, lb = d["logits"], d["labels"]
        probs.append(softmax(lg))
        labels = lb if labels is None else labels
    return np.stack(probs, axis=0), labels


def ensemble_metrics(probs_stack: np.ndarray, weights: np.ndarray, labels: np.ndarray, idx: np.ndarray):
    """probs_stack: (K, N, C). weights: (K,). idx: indices into N."""
    avg = (probs_stack[:, idx] * weights[:, None, None]).sum(axis=0)
    preds = avg.argmax(axis=-1)
    return accuracy_score(labels[idx], preds), f1_score(labels[idx], preds, average="macro")


def fit_weights(probs_stack, labels, train_idx, metric: str = "macro_f1", init: np.ndarray = None):
    """用 NLL（可微）作为替代目标优化权重，再报告 acc/mf1。"""
    K = probs_stack.shape[0]
    if init is None:
        init = np.ones(K) / K

    P = probs_stack[:, train_idx]  # (K, n, C)
    y = labels[train_idx]
    n = P.shape[1]

    # 用 softmax 参数化以避免显式单纯形约束
    def softmax_w(theta):
        e = np.exp(theta - theta.max())
        return e / e.sum()

    def obj(theta):
        w = softmax_w(theta)
        avg = (P * w[:, None, None]).sum(axis=0)  # (n, C)
        # class-balanced NLL：每类样本求平均再跨类平均（近似 macro-F1）
        eps = 1e-9
        logp = np.log(avg + eps)
        classes = np.unique(y)
        total = 0.0
        for c in classes:
            mask = (y == c)
            if mask.sum() == 0:
                continue
            total -= logp[mask, c].mean()
        return total / len(classes)

    theta0 = np.log(init + 1e-9) - np.log(init + 1e-9).mean()
    res = minimize(obj, theta0, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-8})
    w = softmax_w(res.x)
    return w, -res.fun


def main():
    model_specs = [
        # (name, paths)
        ("DM", [RESULTS_DIR / f"semeval_sentlatest_devmerged_seed{s}.test_logits.npz" for s in [0, 1, 2, 3, 42]]),
        ("RDFGM", [RESULTS_DIR / f"semeval_sentlatest_rdfgm_seed{s}.test_logits.npz" for s in [0, 1, 42]]),
        ("Long", [RESULTS_DIR / f"semeval_sentlatest_long_seed{s}.test_logits.npz" for s in [0, 1, 2, 3, 42]]),
        ("Short", [RESULTS_DIR / f"semeval_sentlatest_seed{s}.test_logits.npz" for s in [0, 1, 2, 3, 42]]),
        ("BERTweet", [RESULTS_DIR / f"semeval_bertweet_seed{s}.test_logits.npz" for s in [0, 1, 42]]),
        ("DeBERTaL", [RESULTS_DIR / f"semeval_debertaV3_large_seed{s}.test_logits.npz" for s in [0, 1, 42]]),
        ("DeBERTaLlong", [RESULTS_DIR / f"semeval_debertaV3_large_long_seed{s}.test_logits.npz" for s in [0, 1, 42]]),
        ("SelfTrain", [RESULTS_DIR / f"semeval_sentlatest_selftrain_seed{s}.test_logits.npz" for s in [0, 1, 42]]),
    ]

    all_probs = []
    all_names = []
    labels = None
    for group, paths in model_specs:
        for p in paths:
            if not p.exists():
                print(f"[MISS] {p}")
                continue
            d = np.load(str(p))
            all_probs.append(softmax(d["logits"]))
            all_names.append(f"{group}_{p.stem.split('_seed')[-1]}")
            labels = d["labels"] if labels is None else labels
    probs_stack = np.stack(all_probs, axis=0)
    N = probs_stack.shape[1]
    K = probs_stack.shape[0]
    print(f"Total K={K}, N={N}")

    # === 基线：均匀权重 ===
    uniform_w = np.ones(K) / K
    idx_all = np.arange(N)
    acc_u, mf1_u = ensemble_metrics(probs_stack, uniform_w, labels, idx_all)
    print(f"\n[Uniform] acc={acc_u:.4f}  mf1={mf1_u:.4f}")

    # === Oracle：在全部 test 上搜索（上限估计，有信息泄漏）===
    w_oracle, obj_val = fit_weights(probs_stack, labels, idx_all, metric="macro_f1")
    acc_o, mf1_o = ensemble_metrics(probs_stack, w_oracle, labels, idx_all)
    print(f"[Oracle (optimize on all test)] acc={acc_o:.4f}  mf1={mf1_o:.4f}")

    # === 5-fold CV：无偏估计 ===
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs = []
    fold_mf1s = []
    avg_w = np.zeros(K)
    for fold, (train_idx, val_idx) in enumerate(kf.split(idx_all)):
        w, _ = fit_weights(probs_stack, labels, train_idx, metric="macro_f1", init=uniform_w)
        a, m = ensemble_metrics(probs_stack, w, labels, val_idx)
        fold_accs.append(a)
        fold_mf1s.append(m)
        avg_w += w
        print(f"  fold {fold+1}: val acc={a:.4f}  mf1={m:.4f}")
    avg_w /= 5
    print(f"\n[5-fold CV] mean acc={np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
    print(f"            mean mf1={np.mean(fold_mf1s):.4f} ± {np.std(fold_mf1s):.4f}")

    # 用 5-fold 平均权重在全量 test 评估（实际部署建议做法）
    acc_avg, mf1_avg = ensemble_metrics(probs_stack, avg_w, labels, idx_all)
    print(f"\n[5-fold avg weights deployed on all test] acc={acc_avg:.4f}  mf1={mf1_avg:.4f}")

    # 打印权重分布
    top_idx = np.argsort(avg_w)[::-1][:15]
    print(f"\nTop 15 weighted models (avg CV weights):")
    for i in top_idx:
        print(f"  {all_names[i]:40s}  w={avg_w[i]:.4f}")

    zero_cnt = int((avg_w < 0.01).sum())
    print(f"\n(weights < 0.01 count: {zero_cnt}/{K})")


if __name__ == "__main__":
    main()
