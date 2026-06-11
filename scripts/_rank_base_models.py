"""Rank base models by single-model test macro_f1 to derive teacher weights"""
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

R = Path(__file__).resolve().parent.parent / "results"

specs = [
    ("DM", [0, 1, 2, 3, 42], "semeval_sentlatest_devmerged_seed{}.test_logits.npz"),
    ("RDFGM", [0, 1, 42], "semeval_sentlatest_rdfgm_seed{}.test_logits.npz"),
    ("Long", [0, 1, 2, 3, 42], "semeval_sentlatest_long_seed{}.test_logits.npz"),
    ("Short", [0, 1, 2, 3, 42], "semeval_sentlatest_seed{}.test_logits.npz"),
    ("BERTweet", [0, 1, 42], "semeval_bertweet_seed{}.test_logits.npz"),
    ("DeBERTaL", [0, 1, 42], "semeval_debertaV3_large_seed{}.test_logits.npz"),
    ("DeBERTaLlong", [0, 1, 42], "semeval_debertaV3_large_long_seed{}.test_logits.npz"),
    ("DAPT", [0, 1, 42], "semeval_debertaV3_large_dapt_seed{}.test_logits.npz"),
    ("ST", [0, 1, 42], "semeval_sentlatest_selftrain_seed{}.test_logits.npz"),
    ("ST_S140", [0, 1, 42], "semeval_sentlatest_selftrain_s140_seed{}.test_logits.npz"),
]
rows = []
for grp, seeds, pat in specs:
    for s in seeds:
        p = R / pat.format(s)
        if not p.exists():
            continue
        d = np.load(str(p))
        pr = d["logits"].argmax(-1)
        l = d["labels"]
        acc = accuracy_score(l, pr); mf1 = f1_score(l, pr, average="macro")
        rows.append((grp, s, str(p.stem), acc, mf1))
rows.sort(key=lambda x: -x[4])
print(f"{'rank':>4} {'group':<14} {'seed':<5} {'acc':>7} {'mf1':>7}  name")
for i, (g, s, n, a, m) in enumerate(rows):
    print(f"{i+1:>4} {g:<14} {s:<5} {a:>.4f} {m:>.4f}  {n}")
