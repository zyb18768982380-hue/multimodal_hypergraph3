from transformers import AutoTokenizer, AutoModel
import torch
import pandas as pd
import os

# 自动选择设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).eval().to(device)

def encode(texts, bs=64):
    reps = []
    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        enc = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc, return_dict=True)
            embeds = out.last_hidden_state.mean(dim=1).cpu()
        reps.append(embeds)
    return torch.cat(reps, dim=0)

# 读取数据
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
meta = pd.read_csv(os.path.join(BASE_DIR, "data/MVSA_Single/metadata.csv"))
texts = meta["text"].fillna("").tolist()

# 提取特征
print(f"提取 {len(texts)} 条文本特征...")
text_emb = encode(texts)
print(f"文本特征: {text_emb.shape}")

# 保存
os.makedirs(os.path.join(BASE_DIR, "features"), exist_ok=True)
torch.save({"ids": meta["id"].tolist(), "emb": text_emb}, os.path.join(BASE_DIR, "features/text_emb.pt"))
print("保存完成")