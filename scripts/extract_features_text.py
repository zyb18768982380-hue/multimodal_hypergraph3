import os
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
OUT_DIR = os.path.join(BASE_DIR, "features")
os.makedirs(OUT_DIR, exist_ok=True)

# 加载模型
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name, device=device)

# 收集文本
all_ids, all_texts = [], []
for split in ["train", "test", "val"]:
    text_dir = os.path.join(DATA_DIR, split, "text")
    if not os.path.exists(text_dir):
        continue
    for fname in os.listdir(text_dir):
        fid = os.path.splitext(fname)[0]
        txt_path = os.path.join(text_dir, fname)
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        all_ids.append(fid)
        all_texts.append(text if text else "empty")

print(f"样本数: {len(all_ids)}")

# 提取特征
embs = model.encode(all_texts, batch_size=64, convert_to_tensor=True, show_progress_bar=True)

# 保存
out_path = os.path.join(OUT_DIR, "text_emb.pt")
torch.save({"ids": all_ids, "emb": embs.cpu()}, out_path)
print(f"文本特征: {embs.shape}")  # [N, 384]
print(f"保存至: {out_path}")