#!/usr/bin/env python3
"""
Compute conflict scores between text-only and image-only predictions
for multimodal sentiment classification.

Conflict score measures the disagreement between text and image modalities,
which can be used for sample reweighting or conflict-aware fusion.
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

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


def find_existing_file(base_path: str, extensions: List[str]):
    for ext in extensions:
        candidate = f"{base_path}.{ext}"
        if os.path.isfile(candidate):
            return candidate
    return None


def find_file_in_split(base_dir: str, split: str, subdir: str, sid: str, exts: List[str]) -> Optional[str]:
    """Find file in specific split folder"""
    for ext in exts:
        p = os.path.join(base_dir, split, subdir, sid + ext)
        if os.path.exists(p):
            return p
    return None


def find_file_any_split(base_dir: str, sid: str, subdir: str, exts: List[str]) -> Optional[str]:
    """Search for file across all split folders (train/val/test)"""
    for split in ["train", "val", "test"]:
        p = find_file_in_split(base_dir, split, subdir, sid, exts)
        if p is not None:
            return p
    return None


class RobertaClipConcatClassifier(nn.Module):
    def __init__(
        self,
        roberta_name: str = "roberta-base",
        clip_name: str = "openai/clip-vit-base-patch32",
        num_classes: int = 3,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        baseline_mode: str = "fusion",
        cache_dir: str = None,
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

        self.baseline_mode = str(baseline_mode)
        text_dim = int(self.text_encoder.config.hidden_size)
        img_dim = int(self.image_encoder.config.projection_dim)
        if self.baseline_mode == "text":
            in_dim = text_dim
        elif self.baseline_mode == "image":
            in_dim = img_dim
        elif self.baseline_mode == "fusion":
            in_dim = text_dim + img_dim
        else:
            raise ValueError(f"Unknown baseline_mode: {self.baseline_mode}")

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.baseline_mode == "text":
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            feat = text_feat
        elif self.baseline_mode == "image":
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            feat = img_feat
        else:
            text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            text_feat = text_out.last_hidden_state[:, 0, :]
            img_feat = self.image_encoder.get_image_features(pixel_values=pixel_values)
            feat = torch.cat([text_feat, img_feat], dim=-1)
        logits = self.classifier(feat)
        return logits


def load_model(model_path: str, baseline_mode: str, roberta_name: str, clip_name: str, cache_dir: str, local_files_only: bool, device: str):
    checkpoint = torch.load(model_path, map_location=device)
    
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    
    model = RobertaClipConcatClassifier(
        roberta_name=roberta_name,
        clip_name=clip_name,
        num_classes=3,
        baseline_mode=baseline_mode,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def compute_conflict_scores(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    cache_dir = args.cache_dir.strip() if args.cache_dir else None
    
    from transformers import AutoTokenizer, CLIPProcessor
    
    if args.use_slow_tokenizer:
        from transformers import DebertaV2Tokenizer
        tokenizer = DebertaV2Tokenizer.from_pretrained(
            args.roberta,
            cache_dir=cache_dir,
            local_files_only=args.local_files_only,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.roberta,
            use_fast=True,
            cache_dir=cache_dir,
            local_files_only=args.local_files_only,
        )
    
    clip_processor = CLIPProcessor.from_pretrained(
        args.clip,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )
    
    print(f"Loading text model from {args.text_model}")
    text_model = load_model(
        args.text_model,
        baseline_mode="text",
        roberta_name=args.roberta,
        clip_name=args.clip,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        device=device,
    )
    
    print(f"Loading image model from {args.image_model}")
    image_model = load_model(
        args.image_model,
        baseline_mode="image",
        roberta_name=args.roberta,
        clip_name=args.clip,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        device=device,
    )
    
    with open(args.splits_json, 'r', encoding='utf-8') as f:
        splits = json.load(f)
    
    id2label = read_label_map(args.label_path)
    
    all_ids = splits['train'] + splits['val'] + splits['test']
    
    conflict_scores = {}
    stats = {
        "total": len(all_ids),
        "missing_label": 0,
        "missing_text": 0,
        "missing_image": 0,
        "processing_error": 0,
        "success": 0,
    }
    
    print(f"Computing conflict scores for {len(all_ids)} samples...")
    
    for sample_id in tqdm(all_ids):
        sid = str(sample_id)
        
        if sid not in id2label:
            stats["missing_label"] += 1
            continue
        
        if args.data_layout == "split_folders":
            # Find which split this sample belongs to
            current_split = None
            for split_name in ['train', 'val', 'test']:
                if sample_id in splits[split_name]:
                    current_split = split_name
                    break
            
            if current_split is None:
                stats["missing_label"] += 1
                continue
            
            text_path = find_file_in_split(args.data_dir, current_split, "text", sid, [".txt"])
            image_path = find_file_in_split(args.data_dir, current_split, "images", sid, [".jpg", ".png", ".jpeg"])
        else:
            # any_split: search across all splits
            text_path = find_file_any_split(args.data_dir, sid, "text", [".txt"])
            image_path = find_file_any_split(args.data_dir, sid, "images", [".jpg", ".png", ".jpeg"])
        
        if not text_path:
            stats["missing_text"] += 1
        if not image_path:
            stats["missing_image"] += 1
        if not text_path or not image_path:
            continue
        
        try:
            with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
            if not text:
                text = "empty"
            
            with Image.open(image_path) as img:
                img = img.convert("RGB")
            
            text_inputs = tokenizer(
                text,
                max_length=args.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            image_inputs = clip_processor(images=img, return_tensors="pt")
            
            for k in text_inputs:
                text_inputs[k] = text_inputs[k].to(device)
            for k in image_inputs:
                image_inputs[k] = image_inputs[k].to(device)
            
            with torch.no_grad():
                text_logits = text_model(
                    input_ids=text_inputs['input_ids'],
                    attention_mask=text_inputs['attention_mask'],
                    pixel_values=torch.zeros(1, 3, 224, 224).to(device),
                )
                
                image_logits = image_model(
                    input_ids=torch.zeros(1, args.max_length, dtype=torch.long).to(device),
                    attention_mask=torch.zeros(1, args.max_length, dtype=torch.long).to(device),
                    pixel_values=image_inputs['pixel_values'],
                )
                
                text_probs = F.softmax(text_logits, dim=-1).cpu().numpy()[0]
                image_probs = F.softmax(image_logits, dim=-1).cpu().numpy()[0]
                
                if args.conflict_metric == "kl":
                    conflict = float(np.sum(text_probs * np.log(text_probs / (image_probs + 1e-8) + 1e-8)))
                elif args.conflict_metric == "js":
                    m = (text_probs + image_probs) / 2
                    kl1 = np.sum(text_probs * np.log(text_probs / (m + 1e-8) + 1e-8))
                    kl2 = np.sum(image_probs * np.log(image_probs / (m + 1e-8) + 1e-8))
                    conflict = float((kl1 + kl2) / 2)
                elif args.conflict_metric == "cosine":
                    conflict = 1.0 - float(np.dot(text_probs, image_probs) / (np.linalg.norm(text_probs) * np.linalg.norm(image_probs) + 1e-8))
                else:
                    raise ValueError(f"Unknown conflict metric: {args.conflict_metric}")
                
                conflict_scores[sid] = {
                    "conflict_score": conflict,
                    "text_probs": text_probs.tolist(),
                    "image_probs": image_probs.tolist(),
                    "label": id2label[sid],
                }
                stats["success"] += 1
        
        except Exception as e:
            stats["processing_error"] += 1
            if stats["processing_error"] <= 5:
                print(f"Error processing {sid}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Conflict Score Computation Statistics:")
    print(f"{'='*60}")
    print(f"Total samples:       {stats['total']}")
    print(f"Success:             {stats['success']}")
    print(f"Missing label:       {stats['missing_label']}")
    print(f"Missing text:        {stats['missing_text']}")
    print(f"Missing image:       {stats['missing_image']}")
    print(f"Processing errors:   {stats['processing_error']}")
    print(f"{'='*60}")
    
    if stats["success"] == 0:
        print("\nERROR: No samples were successfully processed!")
        print("Common issues:")
        print("  1. Wrong --data_layout (try 'any_split' instead of 'split_folders')")
        print("  2. Model checkpoint format mismatch")
        print("  3. Data directory path is incorrect")
        return
    
    print(f"Computed conflict scores for {len(conflict_scores)} samples")
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(conflict_scores, f, indent=2)
    
    print(f"Saved conflict scores to {args.output}")
    
    scores = [v['conflict_score'] for v in conflict_scores.values()]
    if len(scores) > 0:
        print(f"\nConflict score statistics:")
        print(f"  Mean: {np.mean(scores):.4f}")
        print(f"  Std:  {np.std(scores):.4f}")
        print(f"  Min:  {np.min(scores):.4f}")
        print(f"  Max:  {np.max(scores):.4f}")
    else:
        print("\nNo conflict scores computed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text_model", type=str, required=True, help="Path to text-only model checkpoint")
    parser.add_argument("--image_model", type=str, required=True, help="Path to image-only model checkpoint")
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_strat_seed42.json"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--data_layout", type=str, default="split_folders", choices=["split_folders", "any_split"])
    
    parser.add_argument("--roberta", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--clip", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--max_length", type=int, default=128)
    
    parser.add_argument("--conflict_metric", type=str, default="kl", choices=["kl", "js", "cosine"], help="Metric to compute conflict score")
    parser.add_argument("--output", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "conflict_scores.json"))
    
    parser.add_argument("--cache_dir", type=str, default="")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    
    args = parser.parse_args()
    
    compute_conflict_scores(args)


if __name__ == "__main__":
    main()
