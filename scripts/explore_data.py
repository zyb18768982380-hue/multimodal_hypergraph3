# scripts/explore_data.py
import os
import random
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
LABEL_PATH = os.path.join(DATA_DIR, "label.txt")
META_PATH = os.path.join(DATA_DIR, "metadata.csv")
IMG_FEAT_PATH = os.path.join(BASE_DIR, "features/image_embeddings.pt")
TXT_FEAT_PATH = os.path.join(BASE_DIR, "features/text_emb.pt")

def check_basic():
    print("=== 1. 加载数据基础信息 ===")
    # 读取标签
    labels = pd.read_csv(LABEL_PATH, sep="\t", header=None, names=["id", "label"])
    print(labels.head())
    print("\n行数:", len(labels))
    print("\n=== 标签分布 ===")
    print(labels["label"].value_counts())

def check_image_files():
    print("\n=== 2. 检查图像文件是否存在 ===")
    total, missing = 0, 0
    for split in ["train", "test", "val"]:
        text_dir = os.path.join(DATA_DIR, split, "text")
        img_dir = os.path.join(DATA_DIR, split, "images")
        if not os.path.exists(text_dir):
            continue
        for fname in os.listdir(text_dir):
            fid = os.path.splitext(fname)[0]
            total += 1
            img_exists = any(os.path.exists(os.path.join(img_dir, fid + ext)) for ext in [".jpg", ".png", ".jpeg"])
            if not img_exists:
                missing += 1
    print(f"总样本: {total}, 缺失图片: {missing}")

def preview_images(n=4):
    print("\n=== 3. 随机展示样本 ===")
    samples = []
    for split in ["train", "test", "val"]:
        text_dir = os.path.join(DATA_DIR, split, "text")
        img_dir = os.path.join(DATA_DIR, split, "images")
        if not os.path.exists(text_dir):
            continue
        for fname in os.listdir(text_dir):
            fid = os.path.splitext(fname)[0]
            txt_path = os.path.join(text_dir, fname)
            for ext in [".jpg", ".png", ".jpeg"]:
                img_path = os.path.join(img_dir, fid + ext)
                if os.path.exists(img_path):
                    samples.append((txt_path, img_path))
                    break
    random.shuffle(samples)
    for txt_path, img_path in samples[:n]:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        plt.figure(figsize=(4, 4))
        plt.imshow(Image.open(img_path).convert("RGB"))
        plt.axis("off")
        plt.title(os.path.basename(img_path))
        plt.show()
        print("文本:", text[:100])
        print("-" * 40)

def check_feature_shapes():
    print("\n=== 4. 检查特征文件 ===")
    for name, path in [("图像特征", IMG_FEAT_PATH), ("文本特征", TXT_FEAT_PATH)]:
        if os.path.exists(path):
            data = torch.load(path)
            if isinstance(data, dict) and "emb" in data:
                print(f"{name}: {data['emb'].shape}")
            else:
                print(f"{name}: {data.shape if hasattr(data, 'shape') else type(data)}")
        else:
            print(f"❌ {name}不存在: {path}")

if __name__ == "__main__":
    check_basic()
    check_image_files()
    preview_images(n=4)
    check_feature_shapes()