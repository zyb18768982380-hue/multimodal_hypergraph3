import os, torch, numpy as np
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class HyperConv(nn.Module):
    """简单超图卷积层"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X, indices, values, shape):
        """
        X: (N, D) 节点特征
        indices: (2, nnz) [row, col]
        values: (nnz,)
        shape: (N, E)
        """
        N, E = shape
        rows, cols = indices[0], indices[1]

        # 构建稀疏关联矩阵 H
        H = torch.zeros(N, E)
        for i in range(len(rows)):
            H[rows[i], cols[i]] = values[i]

        # 计算度矩阵
        Dv = H.sum(dim=1, keepdim=True).clamp(min=1)  # 节点度
        De = H.sum(dim=0, keepdim=True).clamp(min=1)  # 超边度

        # 超图卷积: X' = Dv^-1 @ H @ De^-1 @ H^T @ X
        H_norm = H / Dv  # 节点归一化
        H_norm = H_norm / De  # 超边归一化

        out = H_norm @ (H_norm.T @ X)  # 聚合
        out = self.linear(out)

        return out


def main():
    print("=== Sanity Check ===")

    # 加载超图
    hpath = os.path.join(BASE_DIR, "graphs/H_knn_text.npz")
    arr = np.load(hpath, allow_pickle=True)
    indices = arr['indices']
    values = arr['values']
    shape = tuple(arr['shape'])

    print(f"超图 shape: {shape} (节点, 超边)")
    print(f"连接数: {len(values)}")
    print(f"Indices 样例:\n{indices[:, :10]}")

    # 加载特征
    subset = 500
    t = torch.load(os.path.join(BASE_DIR, "features/text_emb.pt"))['emb'][:subset]
    v = torch.load(os.path.join(BASE_DIR, "features/image_embeddings.pt"))['emb'][:subset]

    # 拼接特征
    X = torch.cat([t, v], dim=1).float()
    print(f"\n输入特征 X: {X.shape}")

    # 测试 HyperConv
    hc = HyperConv(X.shape[1], 128)

    # 截取子图
    mask = (indices[0] < subset) & (indices[1] < subset)
    sub_indices = indices[:, mask]
    sub_values = values[mask]
    sub_shape = (subset, min(subset, shape[1]))

    out = hc(X, sub_indices, sub_values, sub_shape)
    print(f"输出特征: {out.shape}")
    print("\n✓ Forward 成功!")


if __name__ == "__main__":
    main()