#!/usr/bin/env python3
"""
Check if our data split matches typical MVSA splits reported in papers.
"""
import json

def check_split_stats(splits_json_path: str, label_path: str):
    with open(splits_json_path, 'r', encoding='utf-8') as f:
        splits = json.load(f)
    
    # Load labels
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
    
    print("="*60)
    print("Data Split Statistics")
    print("="*60)
    
    total_samples = 0
    for split_name in ['train', 'val', 'test']:
        split_ids = splits[split_name]
        total_samples += len(split_ids)
        
        # Count by label
        label_counts = {'positive': 0, 'neutral': 0, 'negative': 0}
        for sid in split_ids:
            sid = str(sid)
            if sid in id2label:
                label = ['positive', 'neutral', 'negative'][id2label[sid]]
                label_counts[label] += 1
        
        print(f"\n{split_name.upper()}:")
        print(f"  Total: {len(split_ids)}")
        for label in ['positive', 'neutral', 'negative']:
            count = label_counts[label]
            pct = 100 * count / len(split_ids) if len(split_ids) > 0 else 0
            print(f"  {label:8s}: {count:4d} ({pct:5.2f}%)")
    
    print(f"\nTOTAL: {total_samples}")
    
    print("\n" + "="*60)
    print("Typical MVSA-Single splits in papers:")
    print("="*60)
    print("Common setup: 80% train, 10% val, 10% test")
    print("OR: 5-fold cross-validation")
    print("\nIf papers report ~76% accuracy on test set,")
    print("they might be using:")
    print("  1. Different train/test split")
    print("  2. Data cleaning (removed noisy samples)")
    print("  3. Weighted F1 instead of Macro F1")
    print("  4. Different evaluation protocol")


if __name__ == "__main__":
    check_split_stats(
        "data/MVSA_Single/splits_strat_seed42.json",
        "data/MVSA_Single/label.txt"
    )
