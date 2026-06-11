#!/usr/bin/env python3
"""
Clean MVSA dataset by removing high-conflict samples.
"""
import json
import argparse
from pathlib import Path
from typing import Dict, List

def clean_dataset(
    conflict_json_path: str,
    splits_json_path: str,
    output_splits_path: str,
    threshold: float = 0.32,
    verbose: bool = True
):
    """
    Remove high-conflict samples from dataset splits.
    
    Args:
        conflict_json_path: Path to conflict scores JSON
        splits_json_path: Path to original splits JSON
        output_splits_path: Path to save cleaned splits
        threshold: Conflict score threshold (samples > threshold are removed)
        verbose: Print detailed statistics
    """
    
    # Load conflict scores
    with open(conflict_json_path, 'r', encoding='utf-8') as f:
        conflict_data = json.load(f)
    
    # Load original splits
    with open(splits_json_path, 'r', encoding='utf-8') as f:
        original_splits = json.load(f)
    
    # Identify samples to keep
    keep_samples = set()
    removed_samples = set()
    
    for sid, data in conflict_data.items():
        if data['conflict_score'] <= threshold:
            keep_samples.add(sid)
        else:
            removed_samples.add(sid)
    
    # Create cleaned splits
    cleaned_splits = {}
    stats = {'train': {}, 'val': {}, 'test': {}}
    
    for split_name in ['train', 'val', 'test']:
        original_ids = original_splits[split_name]
        cleaned_ids = [sid for sid in original_ids if str(sid) in keep_samples]
        cleaned_splits[split_name] = cleaned_ids
        
        # Compute statistics
        original_count = len(original_ids)
        cleaned_count = len(cleaned_ids)
        removed_count = original_count - cleaned_count
        removed_pct = 100 * removed_count / original_count if original_count > 0 else 0
        
        stats[split_name] = {
            'original': original_count,
            'cleaned': cleaned_count,
            'removed': removed_count,
            'removed_pct': removed_pct
        }
    
    # Save cleaned splits
    output_path = Path(output_splits_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_splits, f, indent=2)
    
    if verbose:
        print("="*60)
        print("Dataset Cleaning Summary")
        print("="*60)
        print(f"Conflict threshold: {threshold:.4f}")
        print(f"\nOverall:")
        total_original = sum(s['original'] for s in stats.values())
        total_cleaned = sum(s['cleaned'] for s in stats.values())
        total_removed = sum(s['removed'] for s in stats.values())
        print(f"  Original samples: {total_original}")
        print(f"  Cleaned samples:  {total_cleaned}")
        print(f"  Removed samples:  {total_removed} ({100*total_removed/total_original:.2f}%)")
        
        print(f"\nPer-split statistics:")
        for split_name in ['train', 'val', 'test']:
            s = stats[split_name]
            print(f"  {split_name:5s}: {s['original']:5d} -> {s['cleaned']:5d} "
                  f"(removed {s['removed']:4d}, {s['removed_pct']:5.2f}%)")
        
        # Analyze removed samples by label
        print(f"\nRemoved samples by label:")
        label_map = {0: 'positive', 1: 'neutral', 2: 'negative'}
        removed_by_label = {'positive': 0, 'neutral': 0, 'negative': 0}
        
        for sid in removed_samples:
            if sid in conflict_data:
                label = label_map[conflict_data[sid]['label']]
                removed_by_label[label] += 1
        
        for label, count in removed_by_label.items():
            pct = 100 * count / total_removed if total_removed > 0 else 0
            print(f"  {label:8s}: {count:4d} ({pct:5.2f}%)")
        
        print(f"\nCleaned splits saved to: {output_path}")
        print("="*60)
    
    return cleaned_splits, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean MVSA dataset by removing high-conflict samples")
    parser.add_argument("--conflict_scores", type=str, 
                       default="data/MVSA_Single/conflict_scores.json",
                       help="Path to conflict scores JSON")
    parser.add_argument("--splits_json", type=str,
                       default="data/MVSA_Single/splits_strat_seed42.json",
                       help="Path to original splits JSON")
    parser.add_argument("--output", type=str,
                       default="data/MVSA_Single/splits_cleaned.json",
                       help="Path to save cleaned splits")
    parser.add_argument("--threshold", type=float, default=0.32,
                       help="Conflict score threshold (default: 0.32, removes ~15%% samples)")
    
    args = parser.parse_args()
    
    clean_dataset(
        conflict_json_path=args.conflict_scores,
        splits_json_path=args.splits_json,
        output_splits_path=args.output,
        threshold=args.threshold,
        verbose=True
    )
