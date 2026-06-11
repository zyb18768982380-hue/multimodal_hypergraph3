import os, torch, torch.nn as nn
import numpy as np


class HyperConv(nn.Module):
    """超图卷积层"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, X, H_indices, H_values, H_shape):
        N, E = H_shape
        device = X.device

        # 修复：先转换为numpy再创建tensor
        indices = np.vstack([H_indices[0], H_indices[1]]).astype(np.int64)
        values = H_values.astype(np.float32)

        H = torch.sparse_coo_tensor(
            torch.from_numpy(indices),
            torch.from_numpy(values),
            (N, E)
        ).to(device).to_dense()

        # 度归一化
        Dv = H.sum(dim=1, keepdim=True).clamp(min=1)
        De = H.sum(dim=0, keepdim=True).clamp(min=1)
        H_norm = (H / Dv) / De

        # 超图卷积
        out = H_norm @ (H_norm.T @ X)
        out = self.act(self.linear(out))
        return out


class SimpleGCN(nn.Module):
    """简单GCN层（不依赖torch_geometric）"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X, edge_index):
        N = X.shape[0]
        device = X.device
        rows, cols = edge_index[0], edge_index[1]

        # 构建邻接矩阵
        A = torch.zeros(N, N, device=device)
        A[rows, cols] = 1.0
        A = A + torch.eye(N, device=device)  # 自环

        # 度归一化
        D = A.sum(dim=1, keepdim=True).clamp(min=1)
        A_norm = A / D

        out = A_norm @ X
        out = self.linear(out)
        return out


class HybridNet(nn.Module):
    """混合模型：GCN + HyperConv + 多模态融合"""

    def __init__(self, in_text, in_img, hidden=256, num_classes=3):
        super().__init__()
        # 投影层
        self.proj_text = nn.Linear(in_text, hidden)
        self.proj_img = nn.Linear(in_img, hidden)

        # 超图卷积
        self.hyper = HyperConv(hidden, hidden)

        # GCN层
        self.gcn = SimpleGCN(hidden, hidden)

        # 融合门控
        self.gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Sigmoid()
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden // 2, num_classes)
        )

    def forward(self, text_emb, img_emb, H_indices, H_values, H_shape, edge_index=None):
        # 投影
        t = torch.relu(self.proj_text(text_emb))
        v = torch.relu(self.proj_img(img_emb))
        x = (t + v) / 2.0

        # 超图卷积
        xh = self.hyper(x, H_indices, H_values, H_shape)

        # GCN（可选）
        if edge_index is not None:
            xg = self.gcn(xh, edge_index)
            # 门控融合
            gate = self.gate(torch.cat([xh, xg], dim=1))
            x = gate * xh + (1 - gate) * xg
        else:
            x = xh

        logits = self.classifier(x)
        return logits


# ===== 测试 =====
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 加载特征
    t = torch.load(os.path.join(BASE_DIR, "features/text_emb.pt"))['emb'][:100]
    v = torch.load(os.path.join(BASE_DIR, "features/image_embeddings.pt"))['emb'][:100]

    # 加载超图
    arr = np.load(os.path.join(BASE_DIR, "graphs/H_knn_text.npz"))
    H_indices = arr['indices']
    H_values = arr['values']
    H_shape = tuple(arr['shape'])

    # 截取子图
    mask = (H_indices[0] < 100) & (H_indices[1] < 100)
    H_indices = H_indices[:, mask]
    H_values = H_values[mask]
    H_shape = (100, 100)

    # 创建模型
    model = HybridNet(in_text=t.shape[1], in_img=v.shape[1], hidden=128, num_classes=3)

    # 前向传播
    logits = model(t, v, H_indices, H_values, H_shape)
    print(f"输入: text {t.shape}, img {v.shape}")
    print(f"输出: {logits.shape}")
    print("✓ HybridNet 测试成功!")