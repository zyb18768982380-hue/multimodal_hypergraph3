import json
from pathlib import Path

rd = Path(r"D:\zyb\multimodal_hypergraph\results")
patterns = [
    "semeval_roberta_base_seed*.json",
    "semeval_debertaV3_base_seed*.json",
    "semeval_sentlatest_selftrain_v3_seed*.json",
    "semeval_debertaV3_large_dapt_seed*.json",
    "semeval_bertweet_seed*.json",
    "semeval_debertaV3_large_seed*.json",
    "semeval_debertaV3_large_long_seed*.json",
]
for pat in patterns:
    print("\n##", pat)
    files = sorted(rd.glob(pat))
    if not files:
        print("none")
    for f in files:
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            t = m.get("test", {})
            if t:
                print(f"{f.stem}: acc={t.get('acc', 0):.4f} mf1={t.get('macro_f1', 0):.4f}")
        except Exception as e:
            print(f.name, e)
