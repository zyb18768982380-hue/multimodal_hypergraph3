import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

R = Path(__file__).resolve().parent.parent / "results"
for tag in ["qwen7b", "qwen7b_v2", "qwen7b_vmin", "qwen7b_vrich", "qwen14b_v2", "qwen14b_vmin", "qwen14b_p1", "qwen14b_v3"]:
    p = R / f"llm_teacher_{tag}_test.npz"
    if not p.exists():
        print(f"{tag}: missing")
        continue
    d = np.load(str(p))
    pr = d["logits"].argmax(-1)
    l = d["labels"]
    print(f"{tag}: acc={accuracy_score(l, pr):.4f}  mf1={f1_score(l, pr, average='macro'):.4f}")
