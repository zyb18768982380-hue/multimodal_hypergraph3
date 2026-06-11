"""Stacking with small MLP meta-learner (sklearn MLPClassifier) on calibrated probs, 5-fold CV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def fit_temperature(logits, labels):
    def nll(T):
        if T <= 0:
            return 1e9
        p = softmax(logits / T)
        n = len(labels)
        return -np.log(p[np.arange(n), labels] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.1, 5.0), method="bounded").x)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--include_selftrain", action="store_true", default=True)
    ap.add_argument("--include_selftrain_s140", action="store_true")
    ap.add_argument("--hidden", type=str, default="64", help="comma sep layer sizes")
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--max_iter", type=int, default=200)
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

    all_logits = []
    labels = None
    for grp, ss, pat in specs:
        for s in ss:
            p = RESULTS_DIR / pat.format(s)
            if not p.exists():
                continue
            d = np.load(str(p))
            all_logits.append(d["logits"].astype(np.float64))
            labels = d["labels"]
    L = np.stack(all_logits, axis=0)
    K, N, C = L.shape
    print(f"K={K} models, N={N}")

    hidden = tuple(int(x) for x in args.hidden.split(","))

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    accs, mf1s = [], []
    for fold, (tr, va) in enumerate(kf.split(np.arange(N))):
        Ts = np.array([fit_temperature(L[k, tr], labels[tr]) for k in range(K)])
        P = softmax(L / Ts[:, None, None])
        Xtr = P[:, tr].transpose(1, 0, 2).reshape(len(tr), K * C)
        Xva = P[:, va].transpose(1, 0, 2).reshape(len(va), K * C)
        mlp = MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=args.alpha,
            max_iter=args.max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=fold,
        )
        mlp.fit(Xtr, labels[tr])
        pred = mlp.predict(Xva)
        a = accuracy_score(labels[va], pred)
        m = f1_score(labels[va], pred, average="macro")
        accs.append(a); mf1s.append(m)
        print(f"  fold {fold+1}: acc={a:.4f} mf1={m:.4f} (iter={mlp.n_iter_})")

    print(f"\nMLP hidden={hidden} alpha={args.alpha}")
    print(f"5-fold mean: acc={np.mean(accs):.4f}±{np.std(accs):.4f}  mf1={np.mean(mf1s):.4f}±{np.std(mf1s):.4f}")


if __name__ == "__main__":
    main()
