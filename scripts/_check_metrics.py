import json
from pathlib import Path

rd = Path(r"D:\zyb\multimodal_hypergraph\results")

for tag in ["roberta_base", "debertaV3_base"]:
    for seed in [42, 1337, 2024]:
        f = rd / f"semeval_{tag}_seed{seed}.json"
        if f.exists():
            m = json.loads(f.read_text())
            t = m["test"]
            print(f"{tag} seed={seed}: acc={t['acc']:.4f}  mf1={t['macro_f1']:.4f}")
