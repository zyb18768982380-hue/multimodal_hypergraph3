#!/usr/bin/env python3
"""
Ensemble evaluation: Combine predictions from multiple seed models using voting.
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict
from collections import Counter

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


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


def find_existing_file(base_dir: str, split: str, subdir: str, sid: str, exts: List[str]):
    """Find file in specific split folder"""
    for ext in exts:
        p = os.path.join(base_dir, split, subdir, sid + ext)
        if os.path.exists(p):
            return p
    return None


def find_file_any_split(base_dir: str, sid: str, subdir: str, exts: List[str]):
    """Search for file across all split folders"""
    for split in ["train", "val", "test"]:
        for ext in exts:
            p = os.path.join(base_dir, split, subdir, sid + ext)
            if os.path.exists(p):
                return p
    return None


class RobertaClipTextOnlyClassifier(nn.Module):
    """Text-only classifier (same as in training script)"""
    def __init__(self, roberta_name: str, num_classes: int = 3, mlp_hidden: int = 256, 
                 dropout: float = 0.2, cache_dir: str = None, local_files_only: bool = False):
        super().__init__()
        from transformers import AutoModel
        
        self.text_encoder = AutoModel.from_pretrained(
            roberta_name, cache_dir=cache_dir, local_files_only=local_files_only
        )
        text_dim = self.text_encoder.config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Linear(text_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes)
        )
    
    def forward(self, input_ids, attention_mask):
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        text_feat = text_out.last_hidden_state[:, 0, :]
        logits = self.classifier(text_feat)
        return logits
    
    def freeze_encoders(self):
        for param in self.text_encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_text_last_n_layers(self, n: int):
        if hasattr(self.text_encoder, 'encoder') and hasattr(self.text_encoder.encoder, 'layer'):
            layers = self.text_encoder.encoder.layer
            for layer in layers[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True


def load_model(model_path: str, roberta_name: str, device: torch.device, 
               cache_dir: str = None, local_files_only: bool = False):
    """Load a single trained model"""
    model = RobertaClipTextOnlyClassifier(
        roberta_name=roberta_name,
        num_classes=3,
        mlp_hidden=256,
        dropout=0.2,
        cache_dir=cache_dir,
        local_files_only=local_files_only
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Handle nested state dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def get_predictions(model, tokenizer, data_dir: str, split_ids: List[str], 
                    id2label: dict, device: torch.device, max_length: int = 128):
    """Get predictions from a single model"""
    predictions = {}
    stats = {'total': 0, 'no_label': 0, 'no_text': 0, 'success': 0}
    
    for sid in tqdm(split_ids, desc="Predicting", leave=False):
        stats['total'] += 1
        sid = str(sid)
        if sid not in id2label:
            stats['no_label'] += 1
            continue
        
        # Find text file
        text_path = find_file_any_split(data_dir, sid, "text", [".txt"])
        if not text_path:
            stats['no_text'] += 1
            continue
        
        # Read text
        with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        if not text:
            text = "empty"
        
        # Tokenize and predict
        inputs = tokenizer(text, return_tensors='pt', max_length=max_length, 
                          truncation=True, padding=True).to(device)
        
        with torch.no_grad():
            logits = model(inputs['input_ids'], inputs['attention_mask'])
            pred = torch.argmax(logits, dim=-1).item()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        
        predictions[sid] = {
            'pred': pred,
            'probs': probs,
            'true_label': id2label[sid]
        }
        stats['success'] += 1
    
    print(f"  Stats: total={stats['total']}, success={stats['success']}, "
          f"no_label={stats['no_label']}, no_text={stats['no_text']}")
    
    return predictions


def ensemble_voting(all_predictions: List[Dict], method: str = 'hard'):
    """
    Combine predictions from multiple models.
    
    Args:
        all_predictions: List of prediction dicts from each model
        method: 'hard' (majority vote) or 'soft' (average probabilities)
    """
    # Get all sample IDs
    all_ids = set()
    for preds in all_predictions:
        all_ids.update(preds.keys())
    
    ensemble_preds = {}
    
    for sid in all_ids:
        # Collect predictions from all models
        model_preds = []
        model_probs = []
        true_label = None
        
        for preds in all_predictions:
            if sid in preds:
                model_preds.append(preds[sid]['pred'])
                model_probs.append(preds[sid]['probs'])
                if true_label is None:
                    true_label = preds[sid]['true_label']
        
        if len(model_preds) == 0:
            continue
        
        if method == 'hard':
            # Majority voting
            vote_counts = Counter(model_preds)
            final_pred = vote_counts.most_common(1)[0][0]
        else:  # soft
            # Average probabilities
            avg_probs = np.mean(model_probs, axis=0)
            final_pred = np.argmax(avg_probs)
        
        ensemble_preds[sid] = {
            'pred': final_pred,
            'true_label': true_label,
            'num_models': len(model_preds)
        }
    
    return ensemble_preds


def evaluate_ensemble(args):
    """Main evaluation function"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load tokenizer
    from transformers import AutoTokenizer
    if args.use_slow_tokenizer:
        from transformers import DebertaV2Tokenizer
        tokenizer = DebertaV2Tokenizer.from_pretrained(
            args.roberta, cache_dir=args.cache_dir, local_files_only=args.local_files_only
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.roberta, use_fast=True, cache_dir=args.cache_dir, local_files_only=args.local_files_only
        )
    
    # Load data splits
    with open(args.splits_json, 'r', encoding='utf-8') as f:
        splits = json.load(f)
    
    id2label = read_label_map(args.label_path)
    
    test_ids = splits['test']
    print(f"Test samples in split: {len(test_ids)}")
    print(f"Labels loaded: {len(id2label)}")
    
    # Check overlap
    test_ids_str = [str(sid) for sid in test_ids]
    overlap = sum(1 for sid in test_ids_str if sid in id2label)
    print(f"Test samples with labels: {overlap}")
    
    # Load all models
    model_paths = []
    seeds_list = [s.strip() for s in args.seeds.split(',')]
    
    for seed in seeds_list:
        # Build path directly
        if '{seed}' in args.model_pattern:
            model_path = args.model_pattern.replace('{seed}', seed)
        else:
            # Fallback: assume pattern ends with .pth
            base = args.model_pattern.replace('.pth', '')
            model_path = f"{base}_seed{seed}.pth"
        
        print(f"Checking: {model_path}")
        if os.path.exists(model_path):
            model_paths.append(model_path)
            print(f"  Found!")
        else:
            print(f"  Not found, trying alternative...")
            # Try alternative pattern
            alt_path = f"models/phase0_text_deberta_tau05_seed{seed}.pth"
            if os.path.exists(alt_path):
                model_paths.append(alt_path)
                print(f"  Found at: {alt_path}")
            else:
                print(f"  Warning: Model not found for seed {seed}")
    
    print(f"\nLoading {len(model_paths)} models...")
    
    # Get predictions from each model
    all_predictions = []
    for i, model_path in enumerate(model_paths):
        print(f"\nModel {i+1}/{len(model_paths)}: {os.path.basename(model_path)}")
        try:
            model = load_model(model_path, args.roberta, device, args.cache_dir, args.local_files_only)
            preds = get_predictions(model, tokenizer, args.data_dir, test_ids, id2label, device, args.max_length)
            all_predictions.append(preds)
            print(f"  Predictions: {len(preds)}")
            if len(preds) == 0:
                print(f"  WARNING: No predictions from this model!")
        except Exception as e:
            print(f"  ERROR loading/predicting: {e}")
            import traceback
            traceback.print_exc()
    
    # Ensemble predictions
    print(f"\n{'='*60}")
    print("Ensemble Evaluation")
    print(f"{'='*60}")
    
    for method in ['hard', 'soft']:
        print(f"\nMethod: {method.upper()} voting")
        ensemble_preds = ensemble_voting(all_predictions, method=method)
        
        # Compute metrics
        y_true = [p['true_label'] for p in ensemble_preds.values()]
        y_pred = [p['pred'] for p in ensemble_preds.values()]
        
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')
        
        print(f"  Test acc:       {acc:.4f}")
        print(f"  Test macro_f1:  {macro_f1:.4f}")
        print(f"  Test weighted_f1: {weighted_f1:.4f}")
        
        if method == 'hard' and len(y_true) > 0:
            # Detailed report for hard voting
            print(f"\nConfusion matrix:")
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
            print(cm)
            
            print(f"\nClassification report:")
            label_names = ['positive', 'neutral', 'negative']
            print(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=label_names, zero_division=0))
    
    print(f"\n{'='*60}")
    print("Comparison with Single Model (best seed)")
    print(f"{'='*60}")
    
    # Evaluate best single model
    best_single_acc = 0
    best_single_f1 = 0
    
    for preds in all_predictions:
        y_true = [p['true_label'] for p in preds.values()]
        y_pred = [p['pred'] for p in preds.values()]
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        
        if macro_f1 > best_single_f1:
            best_single_f1 = macro_f1
            best_single_acc = acc
    
    # Get ensemble results
    ensemble_preds = ensemble_voting(all_predictions, method='hard')
    y_true = [p['true_label'] for p in ensemble_preds.values()]
    y_pred = [p['pred'] for p in ensemble_preds.values()]
    ensemble_acc = accuracy_score(y_true, y_pred)
    ensemble_f1 = f1_score(y_true, y_pred, average='macro')
    
    print(f"Best single model:")
    print(f"  Accuracy:  {best_single_acc:.4f}")
    print(f"  Macro-F1:  {best_single_f1:.4f}")
    
    print(f"\nEnsemble (hard voting):")
    print(f"  Accuracy:  {ensemble_acc:.4f} ({(ensemble_acc-best_single_acc)*100:+.2f}%)")
    print(f"  Macro-F1:  {ensemble_f1:.4f} ({(ensemble_f1-best_single_f1)*100:+.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ensemble evaluation of multiple models")
    parser.add_argument("--model_pattern", type=str, 
                       default="models/phase0_text_deberta_tau05_seed{seed}.pth",
                       help="Model path pattern with {seed} placeholder")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4",
                       help="Comma-separated list of seeds")
    parser.add_argument("--data_dir", type=str, default="data/MVSA_Single")
    parser.add_argument("--splits_json", type=str, default="data/MVSA_Single/splits_strat_seed42.json")
    parser.add_argument("--label_path", type=str, default="data/MVSA_Single/label.txt")
    parser.add_argument("--roberta", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--cache_dir", type=str, default="hf_cache")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    
    args = parser.parse_args()
    evaluate_ensemble(args)
