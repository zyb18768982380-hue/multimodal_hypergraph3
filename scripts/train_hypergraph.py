import os, json, torch, numpy as np
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class HyperConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X, H_indices, H_values, H_shape):
        N, E = H_shape
        device = X.device
        indices = np.vstack([H_indices[0], H_indices[1]]).astype(np.int64)
        values = H_values.astype(np.float32)
        H = torch.sparse_coo_tensor(
            torch.from_numpy(indices), torch.from_numpy(values), (N, E)
        ).to(device).to_dense()
        Dv = H.sum(dim=1, keepdim=True).clamp(min=1)
        De = H.sum(dim=0, keepdim=True).clamp(min=1)
        H_norm = (H / Dv) / De
        out = H_norm @ (H_norm.T @ X)
        return torch.relu(self.linear(out))


class HybridNet(nn.Module):
    def __init__(self, in_text, in_img, hidden=256, num_classes=3):
        super().__init__()
        self.proj_text = nn.Linear(in_text, hidden)
        self.proj_img = nn.Linear(in_img, hidden)
        self.hyper = HyperConv(hidden, hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden // 2, num_classes)
        )

    def forward(self, text_emb, img_emb, H_indices, H_values, H_shape):
        t = torch.relu(self.proj_text(text_emb))
        v = torch.relu(self.proj_img(img_emb))
        x = (t + v) / 2.0
        x = self.hyper(x, H_indices, H_values, H_shape)
        return self.classifier(x)


def load_emb(path):
    d = torch.load(path)
    return [str(i) for i in d['ids']], d['emb']


def load_coo(npz):
    arr = np.load(npz, allow_pickle=True)
    return arr['indices'], arr['values'], tuple(arr['shape'])


# 路径
FEATURES_DIR = os.path.join(BASE_DIR, "features")
DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# 加载特征
ids_t, text_emb = load_emb(os.path.join(FEATURES_DIR, "text_emb.pt"))
ids_i, img_emb = load_emb(os.path.join(FEATURES_DIR, "image_embeddings.pt"))

# 加载标签
labels_df = pd.read_csv(os.path.join(DATA_DIR, "label.txt"), sep="\t", header=None, names=["id", "label"])
label_map = {"positive": 0, "neutral": 1, "negative": 2}
id2label = {str(row["id"]): label_map[row["label"]] for _, row in labels_df.iterrows()}

# 加载划分
splits = json.load(open(os.path.join(DATA_DIR, "splits.json"), "r", encoding="utf-8"))
id2idx = {ids_t[i]: i for i in range(len(ids_t))}
train_idx = [id2idx[i] for i in splits['train'] if i in id2idx and i in id2label]
val_idx = [id2idx[i] for i in splits['val'] if i in id2idx and i in id2label]
test_idx = [id2idx[i] for i in splits['test'] if i in id2idx and i in id2label]

# 构建标签张量（只包含有标签的样本）
labels = torch.tensor([id2label.get(i, 0) for i in ids_t], dtype=torch.long)

# 加载超图
H_indices, H_values, H_shape = load_coo(os.path.join(GRAPHS_DIR, "H_joint_kmeans.npz"))

print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

# 创建模型
model = HybridNet(in_text=text_emb.shape[1], in_img=img_emb.shape[1], hidden=256, num_classes=3)
model.to(device)
text_emb = text_emb.to(device)
img_emb = img_emb.to(device)
labels = labels.to(device)

opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
best_val = 0.0

for epoch in range(1, 51):
    model.train()
    opt.zero_grad()
    logits = model(text_emb, img_emb, H_indices, H_values, H_shape)
    loss = torch.nn.functional.cross_entropy(logits[train_idx], labels[train_idx])
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        preds = logits.argmax(dim=1).cpu().numpy()
        val_acc = accuracy_score(labels[val_idx].cpu().numpy(), preds[val_idx])
        val_f1 = f1_score(labels[val_idx].cpu().numpy(), preds[val_idx], average='macro')

    saved = ""
    if val_f1 > best_val:
        best_val = val_f1
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, "hybrid_best.pth"))
        saved = " ✓ saved"

    print(f"Epoch {epoch:2d} | loss {loss.item():.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}{saved}")

print(f"\nBest val_f1: {best_val:.4f}")
print(f"模型保存至: {MODELS_DIR}/hybrid_best.pth")