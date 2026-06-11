import numpy as np
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def analyze_hypergraph(npz_path, name):
    arr = np.load(npz_path, allow_pickle=True)
    indices = arr['indices']
    shape = tuple(arr['shape'])
    rows, cols = indices[0], indices[1]

    N, E = shape[0], shape[1]
    dv = np.bincount(rows, minlength=N)  # 节点度
    de = np.bincount(cols, minlength=E)  # 超边大小

    print(f"\n=== {name} ===")
    print(f"节点数: {N}, 超边数: {E}, 连接数: {len(rows)}")
    print(f"节点度 Dv: min={dv.min()}, mean={dv.mean():.2f}, max={dv.max()}")
    print(f"超边大小 De: min={de.min()}, mean={de.mean():.2f}, max={de.max()}")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(dv, bins=50, color='steelblue', edgecolor='black')
    axes[0].set_title(f'{name} - Node Degree (Dv)')
    axes[0].set_xlabel('Degree')
    axes[0].set_ylabel('Count')

    axes[1].hist(de, bins=50, color='coral', edgecolor='black')
    axes[1].set_title(f'{name} - Hyperedge Size (De)')
    axes[1].set_xlabel('Size')
    axes[1].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{name}_stats.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    print("=== 超图统计分析 ===")

    graphs = [
        ("H_label.npz", "Label"),
        ("H_knn_text.npz", "KNN_Text"),
        ("H_knn_image.npz", "KNN_Image"),
        ("H_joint_kmeans.npz", "Joint_KMeans")
    ]

    for fname, name in graphs:
        path = os.path.join(GRAPHS_DIR, fname)
        if os.path.exists(path):
            analyze_hypergraph(path, name)
        else:
            print(f"\n跳过: {fname} (文件不存在)")

    print(f"\n图表保存至: {RESULTS_DIR}/")