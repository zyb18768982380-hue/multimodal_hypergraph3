"""错误分析：用 5-fold OOF 拼接出最佳 stacking 预测，分析失败模式。"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import KFold

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"

LABEL_NAMES = ["positive", "neutral", "negative"]


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def fit_T(logits, labels):
    def nll(T):
        if T <= 0:
            return 1e9
        p = softmax(logits / T)
        n = len(labels)
        return -np.log(p[np.arange(n), labels] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.1, 5.0), method="bounded").x)


def load_test_texts():
    """从 manifest 读 test split 的文本，保持顺序与 logits 对齐。"""
    texts = []
    for ln in open(MANIFEST, encoding="utf-8"):
        o = json.loads(ln)
        if o.get("split") == "test":
            texts.append(o.get("text", ""))
    return texts


# 简单规则探针
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]")
NEGATION_WORDS = {"not", "no", "never", "n't", "without", "nothing", "nobody", "neither", "nor", "none"}
SARCASM_HINTS = ["/s", "yeah right", "as if", "sure", "totally", "great...", "lovely..."]


def features(text: str) -> dict:
    t = text.lower()
    toks = t.split()
    return {
        "len": len(text),
        "n_tokens": len(toks),
        "has_emoji": bool(EMOJI_RE.search(text)),
        "n_hashtag": text.count("#"),
        "n_at": text.count("@"),
        "has_url": "http" in t,
        "has_negation": any(w in toks or w in t for w in NEGATION_WORDS),
        "has_sarcasm_hint": any(s in t for s in SARCASM_HINTS),
        "all_caps_ratio": sum(1 for c in text if c.isupper()) / max(1, sum(1 for c in text if c.isalpha())),
        "n_excl": text.count("!"),
        "n_quest": text.count("?"),
        "n_dots": text.count("..."),
    }


def main():
    specs = [
        ("DM", [0, 1, 2, 3, 42], "semeval_sentlatest_devmerged_seed{}.test_logits.npz"),
        ("RDFGM", [0, 1, 42], "semeval_sentlatest_rdfgm_seed{}.test_logits.npz"),
        ("Long", [0, 1, 2, 3, 42], "semeval_sentlatest_long_seed{}.test_logits.npz"),
        ("Short", [0, 1, 2, 3, 42], "semeval_sentlatest_seed{}.test_logits.npz"),
        ("BERTweet", [0, 1, 42], "semeval_bertweet_seed{}.test_logits.npz"),
        ("DeBERTaL", [0, 1, 42], "semeval_debertaV3_large_seed{}.test_logits.npz"),
        ("DeBERTaLlong", [0, 1, 42], "semeval_debertaV3_large_long_seed{}.test_logits.npz"),
        ("SelfTrain", [0, 1, 42], "semeval_sentlatest_selftrain_seed{}.test_logits.npz"),
    ]
    L_list = []
    labels = None
    for grp, ss, pat in specs:
        for s in ss:
            p = RESULTS_DIR / pat.format(s)
            if not p.exists():
                continue
            d = np.load(str(p))
            L_list.append(d["logits"].astype(np.float64))
            labels = d["labels"]
    L = np.stack(L_list, axis=0)
    K, N, C = L.shape
    print(f"K={K} N={N} C={C}")

    # 5-fold OOF 拼出 N 维预测
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(N, dtype=np.int64)
    oof_prob = np.zeros((N, C), dtype=np.float64)
    for fold, (tr, va) in enumerate(kf.split(np.arange(N))):
        Ts = np.array([fit_T(L[k, tr], labels[tr]) for k in range(K)])
        P = softmax(L / Ts[:, None, None])
        Xtr = P[:, tr].transpose(1, 0, 2).reshape(len(tr), K * C)
        Xva = P[:, va].transpose(1, 0, 2).reshape(len(va), K * C)
        meta = LogisticRegression(C=0.3, max_iter=2000)
        meta.fit(Xtr, labels[tr])
        oof_pred[va] = meta.predict(Xva)
        oof_prob[va] = meta.predict_proba(Xva)

    print(f"\nOverall: acc={accuracy_score(labels, oof_pred):.4f}  mf1={f1_score(labels, oof_pred, average='macro'):.4f}")
    print("\nConfusion matrix (rows=true, cols=pred) [pos, neu, neg]:")
    cm = confusion_matrix(labels, oof_pred)
    print(cm)
    print(f"\n{classification_report(labels, oof_pred, target_names=LABEL_NAMES, digits=4)}")

    # 文本对齐
    texts = load_test_texts()
    if len(texts) != N:
        print(f"WARN: text count {len(texts)} != logits {N}")
        return

    # 特征切片，看每段 acc
    feats = [features(t) for t in texts]
    print("\n=== 错误率切片（acc 越低越是瓶颈）===")
    correct = (oof_pred == labels)

    def slice_acc(mask, name):
        if mask.sum() == 0:
            return
        a = correct[mask].mean()
        m = f1_score(labels[mask], oof_pred[mask], average="macro")
        print(f"  {name:30s} n={mask.sum():6d}  acc={a:.4f}  mf1={m:.4f}")

    has_emoji = np.array([f["has_emoji"] for f in feats])
    has_neg = np.array([f["has_negation"] for f in feats])
    has_sarc = np.array([f["has_sarcasm_hint"] for f in feats])
    n_tok = np.array([f["n_tokens"] for f in feats])
    n_excl = np.array([f["n_excl"] for f in feats])
    n_dots = np.array([f["n_dots"] for f in feats])
    n_caps = np.array([f["all_caps_ratio"] for f in feats])

    slice_acc(has_emoji, "has emoji")
    slice_acc(~has_emoji, "no emoji")
    slice_acc(has_neg, "has negation")
    slice_acc(~has_neg, "no negation")
    slice_acc(has_sarc, "sarcasm hint")
    slice_acc(n_tok < 8, "short (<8 tokens)")
    slice_acc((n_tok >= 8) & (n_tok < 20), "mid (8-20 tokens)")
    slice_acc(n_tok >= 20, "long (>=20 tokens)")
    slice_acc(n_excl >= 2, "many ! (>=2)")
    slice_acc(n_dots >= 1, "has ... ellipsis")
    slice_acc(n_caps > 0.3, "ALLCAPS heavy")

    # 按真实/预测交叉
    print("\n=== Cell-wise (true→pred) ===")
    for ti in range(3):
        for pi in range(3):
            if ti == pi:
                continue
            mask = (labels == ti) & (oof_pred == pi)
            n = mask.sum()
            if n == 0:
                continue
            print(f"  {LABEL_NAMES[ti]:8s} -> {LABEL_NAMES[pi]:8s}  n={n}")

    # 高置信错例（meta confidence > 0.8 但错）
    conf = oof_prob.max(axis=-1)
    wrong = ~correct
    hi_conf_wrong = wrong & (conf > 0.8)
    print(f"\n高置信错例 (conf>0.8 但错): n={hi_conf_wrong.sum()}")
    print("Sample 30:")
    idxs = np.where(hi_conf_wrong)[0]
    rng = np.random.default_rng(42)
    for i in rng.choice(idxs, min(30, len(idxs)), replace=False):
        print(f"  [{LABEL_NAMES[labels[i]]:8s} -> {LABEL_NAMES[oof_pred[i]]:8s} conf={conf[i]:.2f}] {texts[i][:160]}")

    # 低置信错例（边缘）
    low_conf_wrong = wrong & (conf < 0.5)
    print(f"\n低置信错例 (conf<0.5 且错): n={low_conf_wrong.sum()}")
    print("Sample 20:")
    idxs = np.where(low_conf_wrong)[0]
    for i in rng.choice(idxs, min(20, len(idxs)), replace=False):
        print(f"  [{LABEL_NAMES[labels[i]]:8s} -> {LABEL_NAMES[oof_pred[i]]:8s} conf={conf[i]:.2f}] {texts[i][:160]}")

    # 保存 OOF 结果供后续使用
    np.savez(
        RESULTS_DIR / "oof_stack_30m_C0.3.npz",
        oof_pred=oof_pred,
        oof_prob=oof_prob,
        labels=labels,
    )
    print(f"\nSaved OOF: {RESULTS_DIR / 'oof_stack_30m_C0.3.npz'}")


if __name__ == "__main__":
    main()
