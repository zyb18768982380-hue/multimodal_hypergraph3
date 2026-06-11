#!/usr/bin/env python3
"""
GNN Baseline for MVSA sentiment classification
Uses pre-extracted text features + text similarity graph + SimpleGCN
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class SimpleGCN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X, edge_index, edge_weight=None):
        N = X.shape[0]
        device = X.device
        rows, cols = edge_index[0], edge_index[1]

        A = torch.zeros(N, N, device=device)
        if edge_weight is not None:
            A[rows, cols] = edge_weight
        else:
            A[rows, cols] = 1.0
        A = A + torch.eye(N, device=device)

        D = A.sum(dim=1, keepdim=True).clamp(min=1)
        A_norm = A / D

        out = A_norm @ X
        out = self.linear(out)
        return out


class GCNClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, num_layers=2, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.gcn_layers = nn.ModuleList()
        
        self.gcn_layers.append(SimpleGCN(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.gcn_layers.append(SimpleGCN(hidden_dim, hidden_dim))
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )
    
    def forward(self, X, edge_index, edge_weight=None):
        for i, gcn in enumerate(self.gcn_layers):
            X = gcn(X, edge_index, edge_weight)
            if i < self.num_layers - 1:
                X = F.relu(X)
        logits = self.classifier(X)
        return logits


def load_embeddings(emb_path: str) -> Tuple[List[str], torch.Tensor]:
    data = torch.load(emb_path)
    ids = [str(i) for i in data['ids']]
    emb = data['emb']
    return ids, emb


def build_knn_graph(embeddings: torch.Tensor, k: int = 10, threshold: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    emb_np = embeddings.cpu().numpy()
    sim_matrix = cosine_similarity(emb_np)
    
    edge_list = []
    weight_list = []
    for i in range(len(sim_matrix)):
        sim_i = sim_matrix[i]
        sim_i[i] = -1
        
        top_k_indices = np.argsort(sim_i)[-k:]
        for j in top_k_indices:
            if sim_matrix[i, j] > threshold:
                edge_list.append([i, j])
                weight_list.append(sim_matrix[i, j])
    
    if len(edge_list) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros(0, dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_weight = torch.tensor(weight_list, dtype=torch.float32)
    
    return edge_index, edge_weight


def evaluate(model, X, edge_index, edge_weight, labels, mask):
    model.eval()
    with torch.no_grad():
        logits = model(X, edge_index, edge_weight)
        preds = torch.argmax(logits[mask], dim=-1).cpu().numpy()
        labels_np = labels[mask].cpu().numpy()
        
        acc = accuracy_score(labels_np, preds)
        macro_f1 = f1_score(labels_np, preds, average='macro')
        
    return acc, macro_f1, preds, labels_np


def run_one_seed(args, seed: int):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print(f"Training seed {seed}")
    print(f"{'='*60}")
    
    ids, embeddings = load_embeddings(args.emb_path)
    id_to_idx = {sid: i for i, sid in enumerate(ids)}
    
    with open(args.splits_json, 'r', encoding='utf-8') as f:
        splits = json.load(f)
    
    with open(args.label_path, 'r', encoding='utf-8') as f:
        id2label = {}
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            sid, lbl = parts[0].strip(), parts[1].strip().lower()
            label_map = {"positive": 0, "neutral": 1, "negative": 2}
            if lbl in label_map:
                id2label[sid] = label_map[lbl]
    
    N = len(ids)
    labels = torch.full((N,), -1, dtype=torch.long)
    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)
    
    for sid in splits['train']:
        sid = str(sid)
        if sid in id_to_idx and sid in id2label:
            idx = id_to_idx[sid]
            labels[idx] = id2label[sid]
            train_mask[idx] = True
    
    for sid in splits['val']:
        sid = str(sid)
        if sid in id_to_idx and sid in id2label:
            idx = id_to_idx[sid]
            labels[idx] = id2label[sid]
            val_mask[idx] = True
    
    for sid in splits['test']:
        sid = str(sid)
        if sid in id_to_idx and sid in id2label:
            idx = id_to_idx[sid]
            labels[idx] = id2label[sid]
            test_mask[idx] = True
    
    print(f"Train: {train_mask.sum().item()}, Val: {val_mask.sum().item()}, Test: {test_mask.sum().item()}")
    
    print(f"Building kNN graph (k={args.k}, threshold={args.sim_threshold})...")
    edge_index, edge_weight = build_knn_graph(embeddings, k=args.k, threshold=args.sim_threshold)
    print(f"Graph edges: {edge_index.shape[1]}")
    print(f"Edge weight range: [{edge_weight.min():.3f}, {edge_weight.max():.3f}]")
    
    X = embeddings.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)
    labels = labels.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)
    
    train_labels = labels[train_mask]
    class_counts = torch.bincount(train_labels, minlength=3).float()
    priors = class_counts / class_counts.sum()
    print(f"Class counts (train): {class_counts.tolist()}")
    print(f"Class priors (train): {priors.tolist()}")
    
    model = GCNClassifier(
        in_dim=X.shape[1],
        hidden_dim=args.hidden_dim,
        num_classes=3,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    if args.loss == 'logit_adjusted':
        tau = args.tau
        logit_adjustments = tau * torch.log(priors + 1e-12)
        print(f"Using logit_adjusted loss with tau={tau}")
        print(f"Logit adjustments: {logit_adjustments.tolist()}")
        
        def criterion(logits, targets):
            adjusted_logits = logits + logit_adjustments.to(logits.device)
            return F.cross_entropy(adjusted_logits, targets)
    else:
        criterion = nn.CrossEntropyLoss()
    
    best_val_f1 = -1.0
    best_model_state = None
    epochs_no_improve = 0
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        logits = model(X, edge_index, edge_weight)
        loss = criterion(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()
        
        train_acc, train_f1, _, _ = evaluate(model, X, edge_index, edge_weight, labels, train_mask)
        val_acc, val_f1, _, _ = evaluate(model, X, edge_index, edge_weight, labels, val_mask)
        
        print(f"Epoch {epoch:3d} | train_loss {loss.item():.4f} | train_f1 {train_f1:.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"Early stopping: no improvement for {epochs_no_improve} epoch(s).")
                break
    
    model.load_state_dict(best_model_state)
    model.to(device)
    
    print(f"\nBest val_f1: {best_val_f1:.4f}")
    
    test_acc, test_f1, test_preds, test_labels = evaluate(model, X, edge_index, edge_weight, labels, test_mask)
    
    print(f"\n=== Test Evaluation (best val model) ===")
    print(f"Test acc:      {test_acc:.4f}")
    print(f"Test macro_f1: {test_f1:.4f}")
    
    cm = confusion_matrix(test_labels, test_preds)
    print(f"Confusion matrix:\n{cm}")
    
    report = classification_report(
        test_labels,
        test_preds,
        target_names=["positive", "neutral", "negative"],
        digits=2,
    )
    print(f"Classification report:\n{report}")
    
    return test_acc, test_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_path", type=str, default=os.path.join(PROJECT_ROOT, "features", "text_emb.pt"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_strat_seed42.json"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    
    parser.add_argument("--k", type=int, default=20, help="Number of nearest neighbors for kNN graph")
    parser.add_argument("--sim_threshold", type=float, default=0.3, help="Cosine similarity threshold for edges")
    
    parser.add_argument("--loss", type=str, default="logit_adjusted", choices=["ce", "logit_adjusted"])
    parser.add_argument("--tau", type=float, default=0.5, help="Temperature for logit_adjusted loss")
    
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=10)
    
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    
    args = parser.parse_args()
    
    seeds_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    
    test_accs = []
    test_f1s = []
    
    for seed in seeds_list:
        acc, f1 = run_one_seed(args, seed)
        test_accs.append(acc)
        test_f1s.append(f1)
    
    if len(test_accs) > 1:
        print(f"\n{'='*60}")
        print(f"=== Summary over seeds ===")
        print(f"{'='*60}")
        print(f"Seeds: {', '.join(map(str, seeds_list))}")
        print(f"Test acc:      mean={np.mean(test_accs):.4f} std={np.std(test_accs):.4f}")
        print(f"Test macro_f1: mean={np.mean(test_f1s):.4f} std={np.std(test_f1s):.4f}")


if __name__ == "__main__":
    main()
