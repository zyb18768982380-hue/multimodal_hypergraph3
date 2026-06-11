import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MVSA_DIR = os.path.join(BASE_DIR, "data", "MVSA")
OUT_DIR = os.path.join(BASE_DIR, "data", "MVSA_Single")
os.makedirs(OUT_DIR, exist_ok=True)

path = os.path.join(MVSA_DIR, "labelResultAll.txt")

df = pd.read_csv(path, sep="\t")
# 第 3 个标注者的 text 情感：第三列，取逗号前面的部分
def get_label(col_value):
    # 例如 "positive,positive" -> "positive"
    return str(col_value).split(",")[0]

labels = []
for _, row in df.iterrows():
    sid = str(row["ID"])
    annot3 = row.iloc[3]   # 第三列
    label = get_label(annot3)
    if label not in ["positive", "neutral", "negative"]:
        continue
    labels.append((sid, label))

out_path = os.path.join(OUT_DIR, "label.txt")
with open(out_path, "w", encoding="utf-8") as f:
    for sid, label in labels:
        f.write(f"{sid}\t{label}\n")

print(f"保存标签到 {out_path}，共 {len(labels)} 条")