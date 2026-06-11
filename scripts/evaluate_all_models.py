"""
统一评估脚本：对比所有训练好的模型
运行方式：python scripts/evaluate_all_models.py
"""

import os, json, torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import pandas as pd
from tabulate import tabulate

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ==================== 模型定义 ====================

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


class MLP(nn.Module):
    """Baseline MLP 模型"""
    def __init__(self, in_dim, hidden, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x): 
        return self.net(x)


class HybridNet(nn.Module):
    """超图模型"""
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


# ==================== 辅助函数 ====================

def load_emb(path):
    d = torch.load(path)
    return [str(i) for i in d['ids']], d['emb']


def load_coo(npz):
    arr = np.load(npz, allow_pickle=True)
    return arr['indices'], arr['values'], tuple(arr['shape'])


def evaluate_model(model, data, indices, labels_np, model_type='hypergraph'):
    """
    评估单个模型
    
    Args:
        model: 模型实例
        data: 数据字典（包含 text_emb, img_emb, H_indices 等）
        indices: 要评估的样本索引（train/val/test）
        labels_np: 标签数组
        model_type: 'baseline' 或 'hypergraph'
    
    Returns:
        metrics: 评估指标字典
    """
    model.eval()
    with torch.no_grad():
        if model_type == 'baseline':
            # Baseline MLP：拼接特征
            X = torch.cat([data['text_emb'], data['img_emb']], dim=1)
            logits = model(X)
        else:
            # Hypergraph 模型
            logits = model(
                data['text_emb'], 
                data['img_emb'], 
                data['H_indices'], 
                data['H_values'], 
                data['H_shape']
            )
        
        preds = logits.argmax(dim=1).cpu().numpy()
    
    # 计算指标
    preds_subset = preds[indices]
    labels_subset = labels_np[indices]
    
    acc = accuracy_score(labels_subset, preds_subset)
    f1_macro = f1_score(labels_subset, preds_subset, average='macro', zero_division=0)
    f1_per_class = f1_score(labels_subset, preds_subset, average=None, zero_division=0)
    precision = precision_score(labels_subset, preds_subset, average='macro', zero_division=0)
    recall = recall_score(labels_subset, preds_subset, average='macro', zero_division=0)
    
    # 混淆矩阵
    cm = confusion_matrix(labels_subset, preds_subset)
    
    return {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_positive': f1_per_class[0],
        'f1_neutral': f1_per_class[1],
        'f1_negative': f1_per_class[2],
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm,
        'predictions': preds_subset
    }


# ==================== 主程序 ====================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")
    
    # 路径
    FEATURES_DIR = os.path.join(BASE_DIR, "features")
    DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
    GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    
    # 加载数据
    print("Loading data...")
    ids_t, text_emb = load_emb(os.path.join(FEATURES_DIR, "text_emb.pt"))
    ids_i, img_emb = load_emb(os.path.join(FEATURES_DIR, "image_embeddings.pt"))
    
    labels_df = pd.read_csv(os.path.join(DATA_DIR, "label.txt"), sep="\t", header=None, names=["id", "label"])
    label_map = {"positive": 0, "neutral": 1, "negative": 2}
    id2label = {str(row["id"]): label_map[row["label"]] for _, row in labels_df.iterrows()}
    
    splits = json.load(open(os.path.join(DATA_DIR, "splits.json"), "r", encoding="utf-8"))
    id2idx = {ids_t[i]: i for i in range(len(ids_t))}
    train_idx = [id2idx[i] for i in splits['train'] if i in id2idx and i in id2label]
    val_idx = [id2idx[i] for i in splits['val'] if i in id2idx and i in id2label]
    test_idx = [id2idx[i] for i in splits['test'] if i in id2idx and i in id2label]
    
    labels = torch.tensor([id2label.get(i, 0) for i in ids_t], dtype=torch.long)
    H_indices, H_values, H_shape = load_coo(os.path.join(GRAPHS_DIR, "H_joint_kmeans.npz"))
    
    # 移动到设备
    text_emb = text_emb.to(device)
    img_emb = img_emb.to(device)
    labels = labels.to(device)
    labels_np = labels.cpu().numpy()
    
    data = {
        'text_emb': text_emb,
        'img_emb': img_emb,
        'H_indices': H_indices,
        'H_values': H_values,
        'H_shape': H_shape
    }
    
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}\n")
    
    # 定义要评估的模型
    models_to_evaluate = [
        {
            'name': 'Baseline (MLP Concat)',
            'path': os.path.join(MODELS_DIR, 'baseline_concat.pth'),
            'type': 'baseline',
            'model_class': MLP,
            'model_args': {'in_dim': text_emb.shape[1] + img_emb.shape[1], 'hidden': 256, 'num_classes': 3}
        },
        {
            'name': 'Hypergraph (原版 Full-batch)',
            'path': os.path.join(MODELS_DIR, 'hybrid_best.pth'),  # 如果有原版的话
            'type': 'hypergraph',
            'model_class': HybridNet,
            'model_args': {'in_text': text_emb.shape[1], 'in_img': img_emb.shape[1], 'hidden': 256, 'num_classes': 3}
        },
        {
            'name': 'Hypergraph (Mini-batch)',
            'path': os.path.join(MODELS_DIR, 'hybrid_minibatch.pth'),
            'type': 'hypergraph',
            'model_class': HybridNet,
            'model_args': {'in_text': text_emb.shape[1], 'in_img': img_emb.shape[1], 'hidden': 256, 'num_classes': 3}
        },
        {
            'name': 'Hypergraph (Best: Mini-batch + Focal)',
            'path': os.path.join(MODELS_DIR, 'hybrid_best.pth'),
            'type': 'hypergraph',
            'model_class': HybridNet,
            'model_args': {'in_text': text_emb.shape[1], 'in_img': img_emb.shape[1], 'hidden': 256, 'num_classes': 3}
        },
        {
            'name': 'Hypergraph (Distillation)',
            'path': os.path.join(MODELS_DIR, 'hybrid_distill.pth'),
            'type': 'hypergraph',
            'model_class': HybridNet,
            'model_args': {'in_text': text_emb.shape[1], 'in_img': img_emb.shape[1], 'hidden': 256, 'num_classes': 3}
        }
    ]
    
    # 评估所有模型
    results = []
    
    for model_info in models_to_evaluate:
        model_path = model_info['path']
        
        if not os.path.exists(model_path):
            print(f"⚠️  Model not found: {model_info['name']} ({model_path})")
            print(f"   Skipping...\n")
            continue
        
        print(f"Evaluating: {model_info['name']}")
        print(f"  Loading from: {model_path}")
        
        # 创建模型
        model = model_info['model_class'](**model_info['model_args'])
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        
        # 评估
        test_metrics = evaluate_model(model, data, test_idx, labels_np, model_info['type'])
        val_metrics = evaluate_model(model, data, val_idx, labels_np, model_info['type'])
        
        results.append({
            'Model': model_info['name'],
            'Test Acc': f"{test_metrics['accuracy']:.4f}",
            'Test F1': f"{test_metrics['f1_macro']:.4f}",
            'Val F1': f"{val_metrics['f1_macro']:.4f}",
            'Pos F1': f"{test_metrics['f1_positive']:.4f}",
            'Neu F1': f"{test_metrics['f1_neutral']:.4f}",
            'Neg F1': f"{test_metrics['f1_negative']:.4f}",
            'Precision': f"{test_metrics['precision']:.4f}",
            'Recall': f"{test_metrics['recall']:.4f}"
        })
        
        print(f"  ✓ Test F1: {test_metrics['f1_macro']:.4f}, Test Acc: {test_metrics['accuracy']:.4f}\n")
    
    # 打印结果表格
    print("\n" + "="*100)
    print("EVALUATION RESULTS - ALL MODELS")
    print("="*100 + "\n")
    
    if results:
        # 主要指标表格
        main_table = []
        for r in results:
            main_table.append([
                r['Model'],
                r['Test Acc'],
                r['Test F1'],
                r['Val F1']
            ])
        
        print("📊 Overall Performance:")
        print(tabulate(main_table, 
                      headers=['Model', 'Test Acc', 'Test F1 (macro)', 'Val F1'],
                      tablefmt='grid'))
        
        # 每个类别的 F1 表格
        print("\n📈 Per-Class F1 Scores:")
        class_table = []
        for r in results:
            class_table.append([
                r['Model'],
                r['Pos F1'],
                r['Neu F1'],
                r['Neg F1']
            ])
        
        print(tabulate(class_table,
                      headers=['Model', 'Positive F1', 'Neutral F1', 'Negative F1'],
                      tablefmt='grid'))
        
        # 精确率和召回率
        print("\n🎯 Precision & Recall:")
        pr_table = []
        for r in results:
            pr_table.append([
                r['Model'],
                r['Precision'],
                r['Recall'],
                r['Test F1']
            ])
        
        print(tabulate(pr_table,
                      headers=['Model', 'Precision', 'Recall', 'F1 (macro)'],
                      tablefmt='grid'))
        
        # 保存到 CSV
        results_df = pd.DataFrame(results)
        output_path = os.path.join(BASE_DIR, "evaluation_results.csv")
        results_df.to_csv(output_path, index=False)
        print(f"\n💾 Results saved to: {output_path}")
        
        # 找出最佳模型
        best_model = max(results, key=lambda x: float(x['Test F1']))
        print(f"\n🏆 Best Model: {best_model['Model']}")
        print(f"   Test F1: {best_model['Test F1']}, Test Acc: {best_model['Test Acc']}")
        
    else:
        print("❌ No models found to evaluate!")
        print("\nMake sure you have trained models in the 'models/' directory:")
        print("  - baseline_concat.pth")
        print("  - hybrid_best.pth")
        print("  - hybrid_minibatch.pth")
        print("  - hybrid_distill.pth")
    
    print("\n" + "="*100)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
