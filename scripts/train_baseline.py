import os, json, torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x): return self.net(x)


def load_emb(path):
    d = torch.load(path)
    return d['ids'], d['emb']


# 加载数据
text_path = os.path.join(BASE_DIR, "features/text_emb.pt")
img_path = os.path.join(BASE_DIR, "features/image_embeddings.pt")
label_path = os.path.join(BASE_DIR, "data/MVSA_Single/label.txt")
splits_path = os.path.join(BASE_DIR, "data/MVSA_Single/splits.json")

ids_t, text_emb = load_emb(text_path)
ids_i, img_emb = load_emb(img_path)

# 加载标签
labels_df = pd.read_csv(label_path, sep="\t", header=None, names=["id", "label"])
label_map = {"positive": 0, "neutral": 1, "negative": 2}
id2label = {str(row["id"]): label_map[row["label"]] for _, row in labels_df.iterrows()}

# 加载划分
splits = json.load(open(splits_path, "r", encoding="utf-8"))

# 构建索引
ids = [str(i) for i in ids_t]
id2idx = {ids[i]: i for i in range(len(ids))}

# 准备数据
train_idx = [id2idx[i] for i in splits['train'] if i in id2idx and i in id2label]
val_idx = [id2idx[i] for i in splits['val'] if i in id2idx and i in id2label]
test_idx = [id2idx[i] for i in splits['test'] if i in id2idx and i in id2label]

labels = np.array([id2label.get(i, 0) for i in ids])

# 拼接特征
X = np.concatenate([text_emb.numpy(), img_emb.numpy()], axis=1)
num_classes = 3

print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
print(f"特征维度: {X.shape[1]}")

# 训练
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MLP(X.shape[1], 256, num_classes).to(device)
X_t = torch.tensor(X, dtype=torch.float32).to(device)
y_t = torch.tensor(labels, dtype=torch.long).to(device)
opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
best_val = 0.0

for epoch in range(1, 21):
    model.train()
    opt.zero_grad()
    out = model(X_t)
    loss = nn.CrossEntropyLoss()(out[train_idx], y_t[train_idx])
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        pred = out.argmax(dim=1).cpu().numpy()
    val_acc = accuracy_score(labels[val_idx], pred[val_idx])
    val_f1 = f1_score(labels[val_idx], pred[val_idx], average='macro')
    print(f"Epoch {epoch:2d} | loss {loss.item():.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}")

    if val_f1 > best_val:
        best_val = val_f1
        torch.save(model.state_dict(), os.path.join(BASE_DIR, "models/baseline_concat.pth"))

print(f"\nBest val_f1: {best_val:.4f}")
print(f"模型保存至: models/baseline_concat.pth")