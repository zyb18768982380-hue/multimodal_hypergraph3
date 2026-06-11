"""
run_hgnn_semeval.py
Transductive HGNN pipeline for SemEval subtask A:
  1. Extract CLS embeddings from fine-tuned DeBERTa-large
  2. Build kNN hypergraph over ALL samples
  3. Train TextHypergraphClassifier (transductive)
  4. Save test logits (.test_logits.npz) for stacking
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results"
FEATURES_DIR = PROJECT_ROOT / "features"
GRAPHS_DIR   = PROJECT_ROOT / "graphs"
PY = sys.executable

LABEL_MAP = {"positive": 0, "neutral": 1, "negative": 2}


# ─── 1. Feature Extraction ────────────────────────────────────────────────────

def extract_semeval_embeddings(
    manifest_path: str,
    model_name: str,
    ckpt_path: str,
    out_path: str,
    batch_size: int = 32,
    max_length: int = 128,
    cache_dir: Optional[str] = None,
) -> None:
    import os
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoTokenizer, AutoModel
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=True, local_files_only=True,
        cache_dir=cache_dir,
    )

    # Load base encoder
    encoder = AutoModel.from_pretrained(
        model_name, local_files_only=True, cache_dir=cache_dir,
    )

    # Load fine-tuned weights: checkpoint uses "text_encoder.*" prefix
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    # Strip "text_encoder." prefix to match AutoModel keys
    PREFIX = "text_encoder."
    remapped = {k[len(PREFIX):]: v for k, v in state.items() if k.startswith(PREFIX)}
    if not remapped:
        raise RuntimeError(f"No keys with prefix '{PREFIX}' found in checkpoint. Keys sample: {list(state.keys())[:5]}")
    # Handle vocab size mismatch (tokenizer was resized during fine-tuning)
    ckpt_vocab_key = "embeddings.word_embeddings.weight"
    if ckpt_vocab_key in remapped:
        ckpt_vocab_size = remapped[ckpt_vocab_key].shape[0]
        cur_vocab_size  = encoder.get_input_embeddings().num_embeddings
        if ckpt_vocab_size != cur_vocab_size:
            print(f"  Resizing vocab: {cur_vocab_size} → {ckpt_vocab_size}")
            encoder.resize_token_embeddings(ckpt_vocab_size)
    missing, unexpected = encoder.load_state_dict(remapped, strict=False)
    print(f"  Loaded {len(remapped)} encoder keys: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"  Missing (first 5): {missing[:5]}")

    encoder = encoder.to(device).eval()

    # Read manifest
    items: List[Tuple[str, str, int, str]] = []   # (uid, split_mapped, label_int, text)
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sp = obj.get("split", "")
            if sp == "unknown":
                continue
            lbl_str = obj.get("label", None)
            if lbl_str is None:
                continue
            if lbl_str not in LABEL_MAP:
                continue
            # Map splits: train+dev → "train", devtest → "dev", test → "test"
            if sp in ("train", "dev"):
                sp_mapped = "train"
            elif sp == "devtest":
                sp_mapped = "dev"
            elif sp == "test":
                sp_mapped = "test"
            else:
                continue
            uid = f"semeval:{sp}:{obj['id']}"
            text = str(obj.get("text", "")).strip()
            if not text:
                continue
            items.append((uid, sp_mapped, LABEL_MAP[lbl_str], text))

    print(f"Total items: {len(items)}")
    by_split = {}
    for _, s, _, _ in items:
        by_split[s] = by_split.get(s, 0) + 1
    print(f"  Splits: {by_split}")

    ids       = [x[0] for x in items]
    splits    = [x[1] for x in items]
    labels    = torch.tensor([x[2] for x in items], dtype=torch.long)

    # Encode in batches
    all_embs: List[torch.Tensor] = []
    for i in range(0, len(items), batch_size):
        batch = items[i: i + batch_size]
        texts = [x[3] for x in batch]
        enc = tokenizer(texts, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = encoder(**enc)
            cls_emb = out.last_hidden_state[:, 0]   # CLS token
        all_embs.append(cls_emb.cpu())
        if i % (batch_size * 20) == 0:
            print(f"  encoded {i}/{len(items)}")

    emb = torch.cat(all_embs, dim=0)
    print(f"Embedding shape: {tuple(emb.shape)}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "emb": emb, "labels": labels, "splits": splits}, out_path)
    print(f"Saved embeddings: {out_path}")


# ─── 2. Hypergraph Building ───────────────────────────────────────────────────

def build_hypergraph(
    emb_path: str,
    out_path: str,
    k: int = 10,
    threshold: float = 0.1,
    device: str = "cuda",
) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from hypergraph_builder import build_knn_hypergraph

    d = torch.load(emb_path, map_location="cpu")
    emb = d["emb"].to(dtype=torch.float32)
    print(f"Building kNN hypergraph: N={emb.shape[0]}, k={k}, threshold={threshold}")
    indices, values, shape = build_knn_hypergraph(
        emb=emb, k=k, threshold=threshold, weight="cosine", device=device,
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, indices=indices, values=values,
             shape=np.array(shape, dtype=np.int64))
    print(f"Saved hypergraph: {out_path}  shape={shape}  nnz={len(values)}")


# ─── 3. HGNN Training (residual design) ──────────────────────────────────────

import torch.nn as nn

class ResHGNN(nn.Module):
    """Project + 1 graph-propagation pass with residual + classify."""
    def __init__(self, in_dim: int, hidden: int, num_labels: int,
                 H: torch.Tensor, Dv: torch.Tensor, De: torch.Tensor,
                 dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.lin  = nn.Linear(hidden, hidden)
        self.cls  = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, hidden // 2),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_labels),
        )
        self.drop = nn.Dropout(dropout)
        self.H = H; self.Dv = Dv; self.De = De

    def _prop(self, X: torch.Tensor) -> torch.Tensor:
        y = torch.sparse.mm(self.H.t(), X) / self.De.unsqueeze(1)
        z = torch.sparse.mm(self.H, y)    / self.Dv.unsqueeze(1)
        return z

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.proj(X))               # 1024 → hidden
        h = self.drop(h)
        z = torch.relu(self.lin(self._prop(h)))     # graph propagation
        h = h + z                                   # residual connection
        return self.cls(h)


def train_hgnn(
    emb_path: str,
    graph_path: str,
    run_name: str,
    out_json: str,
    out_logits: str,
    hidden: int = 512,
    num_layers: int = 1,
    dropout: float = 0.2,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    epochs: int = 500,
    patience: int = 40,
    seed: int = 42,
) -> float:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from train_hypergraph_manifest import (
        load_embeddings, load_hypergraph, build_sparse_H, _metrics,
    )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # Load embeddings & graph
    ids, emb, labels, splits, meta = load_embeddings(emb_path)
    n = emb.shape[0]
    H_idx, H_val, H_shape, _ = load_hypergraph(graph_path)
    if H_shape[0] != n:
        raise RuntimeError(f"Shape mismatch: graph N={H_shape[0]} vs emb N={n}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    H, Dv, De = build_sparse_H(H_idx, H_val, H_shape, device=device)

    train_mask = torch.tensor([s == "train" for s in splits], dtype=torch.bool).to(device)
    dev_mask   = torch.tensor([s == "dev"   for s in splits], dtype=torch.bool).to(device)
    test_mask  = torch.tensor([s == "test"  for s in splits], dtype=torch.bool).to(device)

    num_labels = int(labels.max().item()) + 1
    X = emb.to(dtype=torch.float32, device=device)
    y = labels.to(device)

    model = ResHGNN(
        in_dim=X.shape[1], hidden=hidden, num_labels=num_labels,
        H=H, Dv=Dv, De=De, dropout=dropout,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = None
    best_state = None
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(X)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(X)
            preds = logits.argmax(dim=-1)
            dev_m = _metrics(y[dev_mask].cpu().tolist(), preds[dev_mask].cpu().tolist())

        cur = float(dev_m["macro_f1"])
        if best_val is None or cur > best_val:
            best_val = cur
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        history.append({"epoch": epoch, "loss": float(loss.item()),
                        "dev_acc": float(dev_m["acc"]),
                        "dev_mf1": float(dev_m["macro_f1"])})

        if epoch % 50 == 0 or epoch <= 5:
            print(f"  ep {epoch:3d} | loss {loss.item():.4f} | dev_acc {dev_m['acc']:.4f} | dev_mf1 {dev_m['macro_f1']:.4f} | best {best_val:.4f}")

        if patience > 0 and no_improve >= patience:
            print(f"  Early stop at epoch {epoch} (best mf1={best_val:.4f} @ ep {best_epoch})")
            break

    # Reload best and evaluate test
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    model.eval()
    with torch.no_grad():
        logits = model(X)
        preds  = logits.argmax(dim=-1)
        test_logits_np = logits[test_mask].cpu().numpy()
        test_m = _metrics(y[test_mask].cpu().tolist(), preds[test_mask].cpu().tolist())
        test_labels_np = y[test_mask].cpu().numpy()

    print(f"  [seed={seed}] test_acc={test_m['acc']:.4f}  test_mf1={test_m['macro_f1']:.4f}")

    # Save test logits
    Path(out_logits).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_logits, labels=test_labels_np, logits=test_logits_np)
    print(f"  Saved logits: {out_logits}")

    # Save JSON
    results = {
        "run_name": run_name,
        "emb": emb_path,
        "hypergraph": graph_path,
        "seed": seed,
        "hidden": hidden,
        "num_layers": num_layers,
        "dropout": dropout,
        "lr": lr,
        "best_epoch": best_epoch,
        "best_dev_mf1": best_val,
        "history": history,
        "sizes": {"N": n, "train": int(train_mask.sum()), "dev": int(dev_mask.sum()), "test": int(test_mask.sum())},
        "test": {
            "acc": float(test_m["acc"]),
            "macro_f1": float(test_m["macro_f1"]),
            "weighted_f1": float(test_m["weighted_f1"]),
            "cm": test_m["cm"].tolist() if test_m["cm"] is not None else None,
        },
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved JSON:   {out_json}")

    return float(test_m["acc"])


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_extract", action="store_true", help="Skip feature extraction if .pt already exists")
    ap.add_argument("--skip_graph",   action="store_true", help="Skip graph building if .npz already exists")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--k",    type=int,   default=10)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--hidden",    type=int,   default=256)
    ap.add_argument("--num_layers",type=int,   default=2)
    ap.add_argument("--dropout",   type=float, default=0.3)
    ap.add_argument("--lr",        type=float, default=5e-4)
    ap.add_argument("--epochs",    type=int,   default=300)
    ap.add_argument("--patience",  type=int,   default=30)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    # Paths
    manifest  = str(PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl")
    model_name = "microsoft/deberta-v3-large"
    ckpt_path = str(PROJECT_ROOT / "models" / "text_v2_debertaL_seed0" / "semeval_debertaV3_large_seed0__best.pth")
    cache_dir = str(PROJECT_ROOT / "hf_cache")

    emb_out  = str(FEATURES_DIR / "semeval_debertaL_seed0_cls.pt")
    graph_out = str(GRAPHS_DIR / f"semeval_H_knn_debertaL_k{args.k}_t{int(args.threshold*100):02d}.npz")

    # Step 1: Extract embeddings
    if not args.skip_extract and not Path(emb_out).exists():
        print("\n=== Step 1: Extract DeBERTa-large CLS embeddings ===")
        extract_semeval_embeddings(
            manifest_path=manifest,
            model_name=model_name,
            ckpt_path=ckpt_path,
            out_path=emb_out,
            batch_size=32,
            max_length=128,
            cache_dir=cache_dir,
        )
    else:
        print(f"[skip] Embeddings already exist: {emb_out}")

    # Step 2: Build hypergraph
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.skip_graph and not Path(graph_out).exists():
        print("\n=== Step 2: Build kNN hypergraph ===")
        build_hypergraph(
            emb_path=emb_out,
            out_path=graph_out,
            k=args.k,
            threshold=args.threshold,
            device=device,
        )
    else:
        print(f"[skip] Graph already exists: {graph_out}")

    # Step 3: Train HGNN for each seed
    print("\n=== Step 3: Train HGNN ===")
    results = []
    for seed in seeds:
        run_name  = f"semeval_hgnn_debertaL_k{args.k}_h{args.hidden}_l{args.num_layers}_seed{seed}"
        out_json  = str(RESULTS_DIR / f"{run_name}.json")
        out_logits= str(RESULTS_DIR / f"{run_name}.test_logits.npz")

        if Path(out_logits).exists():
            print(f"[skip] {run_name} already done")
            d = json.load(open(out_json))
            results.append((seed, d["test"]["acc"], d["test"]["macro_f1"]))
            continue

        print(f"\n--- seed={seed} ---")
        acc = train_hgnn(
            emb_path=emb_out,
            graph_path=graph_out,
            run_name=run_name,
            out_json=out_json,
            out_logits=out_logits,
            hidden=args.hidden,
            num_layers=args.num_layers,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=1e-4,
            epochs=args.epochs,
            patience=args.patience,
            seed=seed,
        )
        d = json.load(open(out_json))
        results.append((seed, d["test"]["acc"], d["test"]["macro_f1"]))

    print("\n=== HGNN SemEval Results ===")
    for seed, acc, mf1 in results:
        print(f"  seed={seed}  acc={acc:.4f}  mf1={mf1:.4f}")


if __name__ == "__main__":
    main()
