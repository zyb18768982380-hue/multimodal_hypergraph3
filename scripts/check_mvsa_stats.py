import os
import json
import torch
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")

print("=== MVSA 数据统计 ===\n")

labels_df = pd.read_csv(os.path.join(DATA_DIR, "label.txt"), sep="\t", header=None, names=["id", "label"])
print("1. 标签分布（全部）:")
print(labels_df["label"].value_counts())
print(f"   总计: {len(labels_df)}\n")

splits = json.load(open(os.path.join(DATA_DIR, "splits.json"), "r", encoding="utf-8"))
print("2. 数据划分:")
print(f"   Train: {len(splits['train'])}")
print(f"   Val:   {len(splits['val'])}")
print(f"   Test:  {len(splits['test'])}\n")

label_map = {"positive": 0, "neutral": 1, "negative": 2}
id2label = {str(row["id"]): label_map[row["label"]] for _, row in labels_df.iterrows()}

train_labels = [id2label[i] for i in splits['train'] if i in id2label]
val_labels = [id2label[i] for i in splits['val'] if i in id2label]
test_labels = [id2label[i] for i in splits['test'] if i in id2label]

print("3. 各 split 的标签分布:")
for split_name, split_labels in [("Train", train_labels), ("Val", val_labels), ("Test", test_labels)]:
    counts = pd.Series(split_labels).value_counts().sort_index()
    print(f"   {split_name}:")
    for label_idx, count in counts.items():
        label_name = ["positive", "neutral", "negative"][label_idx]
        print(f"     {label_name}: {count} ({count/len(split_labels)*100:.1f}%)")

text_data = torch.load(os.path.join(FEATURES_DIR, "text_emb.pt"))
img_data = torch.load(os.path.join(FEATURES_DIR, "image_embeddings.pt"))

text_ids = [str(i) for i in text_data['ids']]
img_ids = [str(i) for i in img_data['ids']]

print(f"\n4. 特征文件:")
print(f"   文本特征: {len(text_ids)} 个样本, shape={text_data['emb'].shape}")
print(f"   图像特征: {len(img_ids)} 个样本, shape={img_data['emb'].shape}")

common_ids = set(text_ids) & set(img_ids)
print(f"   共同样本: {len(common_ids)} 个")
print(f"   文本独有: {len(set(text_ids) - set(img_ids))} 个")
print(f"   图像独有: {len(set(img_ids) - set(text_ids))} 个")

H_data = np.load(os.path.join(GRAPHS_DIR, "H_joint_kmeans.npz"), allow_pickle=True)
H_shape = tuple(H_data['shape'])
print(f"\n5. 超图:")
print(f"   H_joint_kmeans.npz shape: {H_shape}")
print(f"   节点数: {H_shape[0]}, 超边数: {H_shape[1]}")

if H_shape[0] != len(common_ids):
    print(f"   ⚠️  警告: 超图节点数 ({H_shape[0]}) != 共同样本数 ({len(common_ids)})")
else:
    print(f"   ✓ 超图节点数与共同样本数一致")

print("\n=== 完成 ===")
