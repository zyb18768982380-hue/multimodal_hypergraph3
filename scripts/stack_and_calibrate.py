"""B+D 组合：每模型 Temperature Scaling 校准 + Stacking 元学习器，5-fold CV 评估。

每折：
- 在 4 折 train_idx 上：
    1) 对每个模型在 train_idx 上拟合一个 temperature T_k（最小化 NLL）
    2) 用所有模型的 calibrated probs (k, n_train, C) 拼接成特征 (n_train, K*C)
       训练一个 meta-learner（多分类 LogReg with L2）
- 在 1 折 val_idx 上：用同样 T_k 校准，预测，评估
最后：5 折平均 acc/mf1，并对照 weighted-ensemble 基线。
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """对单模 logits 拟合最优温度 T，使 NLL 最小。"""
    def nll(T):
        if T <= 0:
            return 1e9
        p = softmax(logits / T)
        n = len(labels)
        return -np.log(p[np.arange(n), labels] + 1e-12).mean()
    res = minimize_scalar(nll, bounds=(0.1, 50.0), method="bounded")
    return float(res.x)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--include_selftrain", action="store_true")
    ap.add_argument("--include_selftrain_s140", action="store_true")
    ap.add_argument("--include_dapt", action="store_true")
    ap.add_argument("--include_dapt_st", action="store_true", help="DAPT-backbone selftrain students (S140 manifest)")
    ap.add_argument("--include_selftrain_v3", action="store_true", help="sentlatest students on v3 pseudo manifest (DAPT+DeBERTaL+BERTweet-augmented pseudo)")
    ap.add_argument("--include_roberta_base", action="store_true", help="roberta-base backbone x3 seeds")
    ap.add_argument("--include_deberta_base", action="store_true", help="deberta-v3-base backbone x3 seeds")
    ap.add_argument("--include_selftrain_v4", action="store_true", help="v4 self-trained students on multi-backbone (sentlatest/bertweet/debertaL/robertaBase/debertaV3Base)")
    ap.add_argument("--include_hgnn", action="store_true", help="ResHGNN transductive models on DeBERTa-large embeddings x3 seeds")
    ap.add_argument("--include_deberta_rdfgm", action="store_true", help="DeBERTa-large R-Drop+FGM x3 seeds")
    ap.add_argument("--include_selftrain_v5", action="store_true", help="v5 self-trained students (sentlatest+debertaL x3 seeds)")
    ap.add_argument("--llm_tags", type=str, default="", help="comma sep LLM tags, e.g. qwen7b_v2")
    ap.add_argument("--C_grid", type=str, default="0.1,0.3,1.0,3.0,10.0")
    ap.add_argument("--meta", type=str, default="logreg", choices=["logreg", "lgbm", "both"])
    args = ap.parse_args()

    specs = [
        ("DM", [0, 1, 2, 3, 42], "semeval_sentlatest_devmerged_seed{}.test_logits.npz"),
        ("RDFGM", [0, 1, 42], "semeval_sentlatest_rdfgm_seed{}.test_logits.npz"),
        ("Long", [0, 1, 2, 3, 42], "semeval_sentlatest_long_seed{}.test_logits.npz"),
        ("Short", [0, 1, 2, 3, 42], "semeval_sentlatest_seed{}.test_logits.npz"),
        ("BERTweet", [0, 1, 42], "semeval_bertweet_seed{}.test_logits.npz"),
        ("DeBERTaL", [0, 1, 42], "semeval_debertaV3_large_seed{}.test_logits.npz"),
        ("DeBERTaLlong", [0, 1, 42], "semeval_debertaV3_large_long_seed{}.test_logits.npz"),
    ]
    if args.include_selftrain:
        specs.append(("SelfTrain", [0, 1, 42], "semeval_sentlatest_selftrain_seed{}.test_logits.npz"))
    if args.include_selftrain_s140:
        specs.append(("SelfTrainS140", [0, 1, 42], "semeval_sentlatest_selftrain_s140_seed{}.test_logits.npz"))
    if args.include_dapt:
        specs.append(("DeBERTaLDapt", [0, 1, 42], "semeval_debertaV3_large_dapt_seed{}.test_logits.npz"))
    if args.include_dapt_st:
        specs.append(("DeBERTaLDaptST", [0, 1, 42], "semeval_debertaV3_large_dapt_selftrain_s140_seed{}.test_logits.npz"))
    if args.include_selftrain_v3:
        specs.append(("SelfTrainV3", [0, 1, 42], "semeval_sentlatest_selftrain_v3_seed{}.test_logits.npz"))
    if args.include_roberta_base:
        specs.append(("RoBERTaBase", [42, 1337, 2024], "semeval_roberta_base_seed{}.test_logits.npz"))
    if args.include_deberta_base:
        specs.append(("DeBERTaV3Base", [42, 1337, 2024], "semeval_debertaV3_base_seed{}.test_logits.npz"))
    if args.include_selftrain_v4:
        specs.append(("STv4_sl",   [0, 1, 42], "semeval_sentlatest_v4_seed{}.test_logits.npz"))
        specs.append(("STv4_bt",   [0, 1, 42], "semeval_bertweet_v4_seed{}.test_logits.npz"))
        specs.append(("STv4_dbL",  [0, 1, 42], "semeval_debertaL_v4_seed{}.test_logits.npz"))
        specs.append(("STv4_rbB",  [0, 1, 42], "semeval_robertaBase_v4_seed{}.test_logits.npz"))
        specs.append(("STv4_dbB",  [0, 1, 42], "semeval_debertaV3Base_v4_seed{}.test_logits.npz"))
    if args.include_hgnn:
        specs.append(("HGNN", [42, 43, 44], "semeval_hgnn_debertaL_k10_h512_l2_seed{}.test_logits.npz"))
    if args.include_deberta_rdfgm:
        specs.append(("DeBERTaL_RDFGM", [0, 1, 42], "semeval_debertaV3_large_rdfgm_seed{}.test_logits.npz"))
    if args.include_selftrain_v5:
        specs.append(("STv5_sl",  [0, 1, 42], "semeval_sentlatest_v5_seed{}.test_logits.npz"))
        specs.append(("STv5_dbL", [0, 1, 42], "semeval_debertaL_v5_seed{}.test_logits.npz"))
    # LLM teacher tags (each tag is a single npz, no seed)
    for tag in [t for t in (args.llm_tags or "").split(",") if t.strip()]:
        specs.append((f"LLM_{tag}", [None], f"llm_teacher_{tag}_test.npz"))
    all_logits = []
    labels = None
    names = []
    for grp, ss, pat in specs:
        for s in ss:
            p = RESULTS_DIR / pat.format(s)
            if not p.exists():
                continue
            d = np.load(str(p))
            all_logits.append(d["logits"].astype(np.float64))
            labels = d["labels"]
            names.append(f"{grp}_{s}")
    L = np.stack(all_logits, axis=0)  # (K, N, C)
    K, N, C = L.shape
    print(f"K={K} models, N={N} samples, C={C} classes")

    # === 基线（参考）：uniform soft voting ===
    P_uniform = softmax(L).mean(axis=0)
    pred_u = P_uniform.argmax(axis=-1)
    print(f"\n[Baseline uniform] acc={accuracy_score(labels, pred_u):.4f}  mf1={f1_score(labels, pred_u, average='macro'):.4f}")

    # === 5-fold CV ===
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    use_logreg = args.meta in ("logreg", "both")
    use_lgbm = args.meta in ("lgbm", "both")
    if use_lgbm:
        import lightgbm as lgb

    C_grid = [float(x) for x in args.C_grid.split(",")] if use_logreg else []
    lgbm_grid = [
        {"num_leaves": 31, "lr": 0.05, "n_estimators": 400, "min_child_samples": 20},
        {"num_leaves": 63, "lr": 0.05, "n_estimators": 600, "min_child_samples": 20},
        {"num_leaves": 15, "lr": 0.03, "n_estimators": 800, "min_child_samples": 50},
    ] if use_lgbm else []
    fold_metrics = {"calib_uniform": []}
    for c in C_grid:
        fold_metrics[f"stack_C={c}"] = []
    for i, _ in enumerate(lgbm_grid):
        fold_metrics[f"lgbm_{i}"] = []
    if use_logreg and use_lgbm:
        fold_metrics["blend_lr1_lgbm2"] = []
        fold_metrics["blend_mean"] = []
    avg_T = np.zeros(K)
    for fold, (tr, va) in enumerate(kf.split(np.arange(N))):
        # 1) 在 train_idx 上拟合每模型温度
        Ts = np.array([fit_temperature(L[k, tr], labels[tr]) for k in range(K)])
        avg_T += Ts

        # 2) 校准后的 probs
        L_calib = L / Ts[:, None, None]
        P_calib = softmax(L_calib)  # (K, N, C)

        # 2a) 校准 + uniform 平均
        Pu = P_calib[:, va].mean(axis=0)
        pred_cu = Pu.argmax(axis=-1)
        a_cu = accuracy_score(labels[va], pred_cu)
        m_cu = f1_score(labels[va], pred_cu, average="macro")
        fold_metrics["calib_uniform"].append((a_cu, m_cu))

        # 3) Stacking meta-learner: 特征 = 校准 probs flatten (n, K*C)
        Xtr = P_calib[:, tr].transpose(1, 0, 2).reshape(len(tr), K * C)
        Xva = P_calib[:, va].transpose(1, 0, 2).reshape(len(va), K * C)
        msg = f"  fold {fold+1}: calib+uni acc={a_cu:.4f}/mf1={m_cu:.4f}"
        lr_probs = {}
        for c in C_grid:
            meta = LogisticRegression(C=c, max_iter=2000)
            meta.fit(Xtr, labels[tr])
            pred_st = meta.predict(Xva)
            a_st = accuracy_score(labels[va], pred_st)
            m_st = f1_score(labels[va], pred_st, average="macro")
            fold_metrics[f"stack_C={c}"].append((a_st, m_st))
            msg += f"  st_C={c}={a_st:.4f}/{m_st:.4f}"
            if use_lgbm:
                lr_probs[c] = meta.predict_proba(Xva)
        lgbm_probs = []
        for i, hp in enumerate(lgbm_grid):
            lg = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=C,
                num_leaves=hp["num_leaves"],
                learning_rate=hp["lr"],
                n_estimators=hp["n_estimators"],
                min_child_samples=hp["min_child_samples"],
                subsample=0.9,
                colsample_bytree=0.8,
                reg_alpha=0.0,
                reg_lambda=0.1,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )
            lg.fit(Xtr, labels[tr])
            pred_lg = lg.predict(Xva)
            a_lg = accuracy_score(labels[va], pred_lg)
            m_lg = f1_score(labels[va], pred_lg, average="macro")
            fold_metrics[f"lgbm_{i}"].append((a_lg, m_lg))
            msg += f"  lgbm{i}={a_lg:.4f}/{m_lg:.4f}"
            if use_logreg:
                lgbm_probs.append(lg.predict_proba(Xva))
        if use_logreg and use_lgbm and lr_probs and lgbm_probs:
            # blend_lr1_lgbm2: LR at C=1.0 + LGBM model 2 (or best by fold) averaged
            lr_best = lr_probs.get(1.0, list(lr_probs.values())[-1])
            lgbm_best = lgbm_probs[-1]  # lgbm_2
            blend = 0.5 * lr_best + 0.5 * lgbm_best
            pred_b = blend.argmax(axis=-1)
            ab = accuracy_score(labels[va], pred_b); mb = f1_score(labels[va], pred_b, average="macro")
            fold_metrics["blend_lr1_lgbm2"].append((ab, mb))
            # blend_mean: unweighted mean over all LR + all LGBM probs
            lr_avg = np.stack(list(lr_probs.values()), axis=0).mean(axis=0)
            lgbm_avg = np.stack(lgbm_probs, axis=0).mean(axis=0)
            all_p = np.stack(list(lr_probs.values()) + lgbm_probs, axis=0).mean(axis=0)
            pred_m = all_p.argmax(axis=-1)
            am = accuracy_score(labels[va], pred_m); mm = f1_score(labels[va], pred_m, average="macro")
            fold_metrics["blend_mean"].append((am, mm))
            msg += f"  bl_lr1_lgbm2={ab:.4f}/{mb:.4f}  bl_mean={am:.4f}/{mm:.4f}"
            # sweep blend weights
            for w_lr in [0.3, 0.4, 0.6, 0.7, 0.8]:
                p = w_lr * lr_avg + (1 - w_lr) * lgbm_avg
                pr = p.argmax(axis=-1)
                k = f"blend_w{w_lr}"
                fold_metrics.setdefault(k, []).append((accuracy_score(labels[va], pr), f1_score(labels[va], pr, average="macro")))
        print(msg)

    avg_T /= 5
    print("\nAverage temperatures:")
    for k in range(K):
        print(f"  {names[k]:40s}  T={avg_T[k]:.3f}")

    print("\n=== 5-fold CV mean ===")
    for key in list(fold_metrics.keys()):
        a = np.mean([x[0] for x in fold_metrics[key]])
        m = np.mean([x[1] for x in fold_metrics[key]])
        sa = np.std([x[0] for x in fold_metrics[key]])
        sm = np.std([x[1] for x in fold_metrics[key]])
        print(f"  {key:20s} acc={a:.4f}±{sa:.4f}  mf1={m:.4f}±{sm:.4f}")


if __name__ == "__main__":
    main()
