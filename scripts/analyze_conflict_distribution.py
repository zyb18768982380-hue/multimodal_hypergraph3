#!/usr/bin/env python3
"""
Analyze conflict score distribution to determine cleaning threshold.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def analyze_conflict_distribution(conflict_json_path: str):
    """Analyze and visualize conflict score distribution"""
    
    with open(conflict_json_path, 'r', encoding='utf-8') as f:
        conflict_data = json.load(f)
    
    scores = [data['conflict_score'] for data in conflict_data.values()]
    scores = np.array(scores)
    
    print("="*60)
    print("Conflict Score Distribution Analysis")
    print("="*60)
    print(f"Total samples: {len(scores)}")
    print(f"\nStatistics:")
    print(f"  Mean:   {np.mean(scores):.4f}")
    print(f"  Std:    {np.std(scores):.4f}")
    print(f"  Min:    {np.min(scores):.4f}")
    print(f"  Max:    {np.max(scores):.4f}")
    print(f"  Median: {np.median(scores):.4f}")
    
    print(f"\nPercentiles:")
    for p in [25, 50, 75, 90, 95, 99]:
        val = np.percentile(scores, p)
        print(f"  {p}th: {val:.4f}")
    
    print(f"\nSamples by threshold:")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        count = np.sum(scores > threshold)
        pct = 100 * count / len(scores)
        print(f"  > {threshold:.1f}: {count:5d} samples ({pct:5.2f}%)")
    
    # Analyze by label
    print(f"\nConflict scores by label:")
    label_scores = {'positive': [], 'neutral': [], 'negative': []}
    label_map = {0: 'positive', 1: 'neutral', 2: 'negative'}
    
    for sid, data in conflict_data.items():
        label = label_map[data['label']]
        label_scores[label].append(data['conflict_score'])
    
    for label, scores_list in label_scores.items():
        if len(scores_list) > 0:
            mean_score = np.mean(scores_list)
            print(f"  {label:8s}: mean={mean_score:.4f}, n={len(scores_list)}")
    
    # Recommend threshold
    print(f"\n{'='*60}")
    print("Recommended thresholds:")
    print("="*60)
    print("  Conservative (keep 90%): threshold = {:.4f}".format(np.percentile(scores, 90)))
    print("  Moderate (keep 85%):     threshold = {:.4f}".format(np.percentile(scores, 85)))
    print("  Aggressive (keep 80%):   threshold = {:.4f}".format(np.percentile(scores, 80)))
    print("\nRecommendation: Start with moderate (85th percentile)")
    
    return scores


if __name__ == "__main__":
    conflict_json = "data/MVSA_Single/conflict_scores.json"
    scores = analyze_conflict_distribution(conflict_json)
