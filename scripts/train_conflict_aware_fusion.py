#!/usr/bin/env python3
"""
Phase 2: Conflict-Aware Fusion + Robust Loss
Train multimodal sentiment classifier with:
1. Conflict-aware gated fusion (gate uses conflict scores)
2. Robust loss functions (GCE, Focal, etc.)
3. Sample reweighting based on conflict

This is designed to handle noisy/conflicting samples in original MVSA data.
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from robust_losses import GeneralizedCrossEntropy, FocalLoss


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class ConflictAwareGatedFusion(nn.Module):
    """
    Conflict-Aware Gated Fusion
    
    Gate mechanism takes conflict score as additional input:
    gate = sigmoid(W * [text_feat; image_feat; conflict_score])
    """
    def __init__(
        self,
        roberta_name: str = "roberta-base",
        clip_name: str = "openai/clip-vit-base-patch32",
        num_classes: int = 3,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        use_conflict: bool = True,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.text_encoder = AutoModel.from_pretrained(
            roberta_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.image_encoder = CLIPModel.from_pretrained(
            clip_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        text_dim = int(self.text_encoder.config.hidden_size)
        img_dim = int(self.image_encoder.config.projection_dim)
        
        self.text_proj = nn.Linear(text_dim, mlp_hidden)
        self.image_proj = nn.Linear(img_dim, mlp_hidden)
        
        self.use_conflict = use_conflict
        gate_input_dim = mlp_hidden * 2 + (1 if use_conflict else 0)
        
        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def freeze_encoders(self) -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False

    def unfreeze_text_last_n_layers(self, n: int) -> None:
        if n <= 0:
            return
        enc = getattr(self.text_encoder, "encoder", None)
        layers = getattr(enc, "layer", None) if enc is not None else None
        if layers is None:
            raise RuntimeError("Cannot unfreeze text layers")
        total = len(layers)
        n = min(int(n), int(total))
        for layer in layers[total - n :]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask, pixel_values, conflict_scores=None):
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        text_feat = text_out.last_hidden_state[:, 0, :]
        img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
        
        text_proj = torch.relu(self.text_proj(text_feat))
        img_proj = torch.relu(self.image_proj(img_feat))
        
        if self.use_conflict and conflict_scores is not None:
            gate_input = torch.cat([text_proj, img_proj, conflict_scores.unsqueeze(1)], dim=-1)
        else:
            gate_input = torch.cat([text_proj, img_proj], dim=-1)
        
        gate_weight = self.gate(gate_input)
        fused = gate_weight * text_proj + (1 - gate_weight) * img_proj
        
        logits = self.classifier(fused)
        return logits


def read_label_map(label_path: str) -> dict:
    label_map = {"positive": 0, "neutral": 1, "negative": 2}
    id2label = {}
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            sid, lbl = parts[0].strip(), parts[1].strip().lower()
            if lbl not in label_map:
                continue
            id2label[str(sid)] = label_map[lbl]
    return id2label


def load_conflict_scores(conflict_json_path: str) -> dict:
    if not os.path.exists(conflict_json_path):
        print(f"Warning: Conflict scores file not found: {conflict_json_path}")
        return {}
    
    with open(conflict_json_path, 'r', encoding='utf-8') as f:
        conflict_data = json.load(f)
    
    conflict_scores = {sid: data['conflict_score'] for sid, data in conflict_data.items()}
    return conflict_scores


def find_existing_file(base_path: str, extensions: List[str]):
    for ext in extensions:
        candidate = f"{base_path}.{ext}"
        if os.path.isfile(candidate):
            return candidate
    return None


def find_file_in_split(base_dir: str, split: str, subdir: str, sid: str, exts: List[str]) -> Optional[str]:
    for ext in exts:
        p = os.path.join(base_dir, split, subdir, sid + ext)
        if os.path.exists(p):
            return p
    return None


def find_file_any_split(base_dir: str, sid: str, subdir: str, exts: List[str]) -> Optional[str]:
    for split in ["train", "val", "test"]:
        p = find_file_in_split(base_dir, split, subdir, sid, exts)
        if p is not None:
            return p
    return None


class MVSADataset:
    def __init__(self, base_dir, split, splits_json, id2label, conflict_scores, data_layout="split_folders"):
        self.base_dir = base_dir
        self.split = split
        self.data_layout = data_layout
        self.samples = []
        self.stats = {
            "requested": 0,
            "kept": 0,
            "missing_label": 0,
            "missing_text": 0,
            "missing_image": 0,
        }
        
        with open(splits_json, "r", encoding="utf-8") as f:
            splits = json.load(f)
        ids = splits.get(split, [])
        
        for sid in ids:
            self.stats["requested"] += 1
            sid = str(sid)
            if sid not in id2label:
                self.stats["missing_label"] += 1
                continue
            
            if data_layout == "split_folders":
                text_path = find_file_in_split(base_dir, split, "text", sid, [".txt"])
                image_path = find_file_in_split(base_dir, split, "images", sid, [".jpg", ".png", ".jpeg"])
            else:
                text_path = find_file_any_split(base_dir, sid, "text", [".txt"])
                image_path = find_file_any_split(base_dir, sid, "images", [".jpg", ".png", ".jpeg"])

            if not text_path or not image_path:
                if not text_path:
                    self.stats["missing_text"] += 1
                if not image_path:
                    self.stats["missing_image"] += 1
                continue
            
            conflict_score = conflict_scores.get(sid, 0.0)
            
            self.samples.append({
                'id': sid,
                'text_path': text_path,
                'image_path': image_path,
                'label': id2label[sid],
                'conflict_score': conflict_score,
            })
            self.stats["kept"] += 1
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


def build_collate_fn(tokenizer, clip_processor, max_length: int):
    def collate(samples):
        texts = []
        images = []
        labels = []
        conflict_scores = []
        
        for s in samples:
            with open(s['text_path'], "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read().strip()
            texts.append(txt if txt else "empty")
            
            try:
                with Image.open(s['image_path']) as img:
                    images.append(img.convert("RGB"))
            except Exception:
                images.append(Image.new('RGB', (224, 224), color='white'))
            
            labels.append(s['label'])
            conflict_scores.append(s['conflict_score'])
        
        text_inputs = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        image_inputs = clip_processor(images=images, return_tensors="pt")
        
        batch = {
            'input_ids': text_inputs['input_ids'],
            'attention_mask': text_inputs['attention_mask'],
            'pixel_values': image_inputs['pixel_values'],
            'conflict_scores': torch.tensor(conflict_scores, dtype=torch.float32),
        }
        
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        return batch, labels_tensor
    
    return collate


def evaluate(model, loader, device, use_conflict):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch, labels in loader:
            for k in batch:
                batch[k] = batch[k].to(device)
            labels = labels.to(device)
            
            if use_conflict:
                logits = model(
                    batch['input_ids'],
                    batch['attention_mask'],
                    batch['pixel_values'],
                    batch['conflict_scores'],
                )
            else:
                logits = model(
                    batch['input_ids'],
                    batch['attention_mask'],
                    batch['pixel_values'],
                )
            
            preds = logits.argmax(dim=-1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["positive", "neutral", "negative"])
    
    return acc, macro_f1, cm, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_strat_seed42.json"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--conflict_scores", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "conflict_scores.json"))
    parser.add_argument("--data_layout", type=str, default="split_folders")
    
    parser.add_argument("--roberta", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--clip", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--mlp_hidden", type=int, default=256)
    
    parser.add_argument("--use_conflict", action="store_true", help="Use conflict scores in gate")
    parser.add_argument("--loss_type", type=str, default="gce", choices=["ce", "gce", "focal"])
    parser.add_argument("--gce_q", type=float, default=0.7, help="q parameter for GCE loss")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="gamma for Focal loss")
    parser.add_argument("--conflict_reweight", action="store_true", help="Reweight samples by conflict")
    parser.add_argument("--min_weight", type=float, default=0.2, help="Min weight for high-conflict samples")
    parser.add_argument("--logit_adjusted", action="store_true", help="Apply logit adjustment before robust loss")
    parser.add_argument("--tau", type=float, default=0.5, help="Tau for logit adjustment")
    
    parser.add_argument("--freeze_encoders", action="store_true")
    parser.add_argument("--unfreeze_text_layers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--save_name", type=str, default="phase2_conflict_aware.pth")
    
    parser.add_argument("--cache_dir", type=str, default="")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    
    args = parser.parse_args()
    
    seeds_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cache_dir = args.cache_dir.strip() if args.cache_dir else None
    
    from transformers import AutoTokenizer, CLIPProcessor
    from torch.utils.data import DataLoader
    
    all_results = []
    
    for seed in seeds_list:
        set_seed(seed)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n{'='*60}")
        print(f"Training seed {seed}")
        print(f"{'='*60}")
        print(f"Device: {device}")
        
        id2label = read_label_map(args.label_path)
        conflict_scores = load_conflict_scores(args.conflict_scores)
        
        print(f"Loaded {len(conflict_scores)} conflict scores")
        
        train_ds = MVSADataset(args.data_dir, "train", args.splits_json, id2label, conflict_scores, args.data_layout)
        val_ds = MVSADataset(args.data_dir, "val", args.splits_json, id2label, conflict_scores, args.data_layout)
        test_ds = MVSADataset(args.data_dir, "test", args.splits_json, id2label, conflict_scores, args.data_layout)

        print(f"Train stats: {train_ds.stats}")
        print(f"Val stats:   {val_ds.stats}")
        print(f"Test stats:  {test_ds.stats}")
        print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
        if len(test_ds) < 1500:
            print(
                f"Warning: Test set seems too small ({len(test_ds)}). "
                f"This usually means --data_layout is wrong for your dataset. "
                f"Try --data_layout any_split (recommended for MVSA_Single in this repo).",
                file=sys.stderr,
            )
        
        if args.use_slow_tokenizer:
            from transformers import DebertaV2Tokenizer
            tokenizer = DebertaV2Tokenizer.from_pretrained(args.roberta, cache_dir=cache_dir, local_files_only=args.local_files_only)
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.roberta, use_fast=True, cache_dir=cache_dir, local_files_only=args.local_files_only)
        
        clip_processor = CLIPProcessor.from_pretrained(args.clip, cache_dir=cache_dir, local_files_only=args.local_files_only)
        
        collate_fn = build_collate_fn(tokenizer, clip_processor, args.max_length)
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        
        model = ConflictAwareGatedFusion(
            roberta_name=args.roberta,
            clip_name=args.clip,
            num_classes=3,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            use_conflict=args.use_conflict,
            cache_dir=cache_dir,
            local_files_only=args.local_files_only,
        ).to(device)
        
        if args.freeze_encoders:
            model.freeze_encoders()
        if args.unfreeze_text_layers > 0:
            model.unfreeze_text_last_n_layers(args.unfreeze_text_layers)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # Build criterion. If conflict_reweight=True, we need per-sample loss (reduction='none').
        if args.loss_type == "gce":
            criterion = GeneralizedCrossEntropy(q=args.gce_q, reduction=('none' if args.conflict_reweight else 'mean'))
        elif args.loss_type == "focal":
            criterion = FocalLoss(gamma=args.focal_gamma, reduction=('none' if args.conflict_reweight else 'mean'))
        else:
            criterion = nn.CrossEntropyLoss(reduction=('none' if args.conflict_reweight else 'mean'))

        # Logit adjustment (class imbalance) computed from train set labels
        logit_adjustments = None
        if args.logit_adjusted:
            train_labels = torch.tensor([s['label'] for s in train_ds.samples], dtype=torch.long)
            counts = torch.bincount(train_labels, minlength=3).float()
            priors = counts / counts.sum().clamp(min=1.0)
            logit_adjustments = (args.tau * torch.log(priors + 1e-12)).to(device)
            print(f"Class counts (train): {counts.tolist()}")
            print(f"Class priors (train): {priors.tolist()}")
        
        best_val_f1 = -1.0
        best_model_state = None
        epochs_no_improve = 0
        
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            
            for batch, labels in train_loader:
                for k in batch:
                    batch[k] = batch[k].to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                if args.use_conflict:
                    logits = model(batch['input_ids'], batch['attention_mask'], batch['pixel_values'], batch['conflict_scores'])
                else:
                    logits = model(batch['input_ids'], batch['attention_mask'], batch['pixel_values'])

                if logit_adjustments is not None:
                    logits = logits + logit_adjustments
                
                if args.conflict_reweight:
                    loss_per_sample = criterion(logits, labels)
                    if loss_per_sample.dim() != 1 or loss_per_sample.shape[0] != labels.shape[0]:
                        raise RuntimeError(
                            f"Expected per-sample loss shape (B,), got {tuple(loss_per_sample.shape)}. "
                            f"Make sure criterion uses reduction='none'."
                        )
                    weights = torch.clamp(1.0 - batch['conflict_scores'], min=args.min_weight, max=1.0).to(device)
                    loss = (loss_per_sample * weights).mean()
                else:
                    loss = criterion(logits, labels)
                
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            
            val_acc, val_f1, _, _ = evaluate(model, val_loader, device, args.use_conflict)
            
            print(f"Epoch {epoch:3d} | train_loss {np.mean(losses):.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}")
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if args.patience > 0 and epochs_no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        model.load_state_dict(best_model_state)
        model.to(device)
        
        test_acc, test_f1, test_cm, test_report = evaluate(model, test_loader, device, args.use_conflict)
        
        print(f"\n=== Test Results (seed {seed}) ===")
        print(f"Test acc:      {test_acc:.4f}")
        print(f"Test macro_f1: {test_f1:.4f}")
        print(f"Confusion matrix:\n{test_cm}")
        print(f"Classification report:\n{test_report}")
        
        all_results.append({'acc': test_acc, 'macro_f1': test_f1})
    
    if len(all_results) > 1:
        accs = [r['acc'] for r in all_results]
        f1s = [r['macro_f1'] for r in all_results]
        print(f"\n{'='*60}")
        print(f"=== Summary over seeds ===")
        print(f"{'='*60}")
        print(f"Seeds: {', '.join(map(str, seeds_list))}")
        print(f"Test acc:      mean={np.mean(accs):.4f} std={np.std(accs):.4f}")
        print(f"Test macro_f1: mean={np.mean(f1s):.4f} std={np.std(f1s):.4f}")


if __name__ == "__main__":
    main()
