#!/usr/bin/env python3
"""
Analyze characteristics of removed high-conflict samples.
"""
import json
import numpy as np

def analyze_removed_samples(conflict_json_path: str, threshold: float = 0.32):
    with open(conflict_json_path, 'r', encoding='utf-8') as f:
        conflict_data = json.load(f)
    
    label_map = {0: 'positive', 1: 'neutral', 2: 'negative'}
    
    # Separate into kept and removed
    kept = []
    removed = []
    
    for sid, data in conflict_data.items():
        if data['conflict_score'] <= threshold:
            kept.append(data)
        else:
            removed.append(data)
    
    print("="*60)
    print(f"Analysis of Removed Samples (threshold={threshold})")
    print("="*60)
    
    print(f"\nTotal samples: {len(conflict_data)}")
    print(f"Kept:    {len(kept)} ({100*len(kept)/len(conflict_data):.2f}%)")
    print(f"Removed: {len(removed)} ({100*len(removed)/len(conflict_data):.2f}%)")
    
    # Analyze removed by label
    print(f"\nRemoved samples by label:")
    removed_by_label = {'positive': 0, 'neutral': 0, 'negative': 0}
    total_by_label = {'positive': 0, 'neutral': 0, 'negative': 0}
    
    for data in conflict_data.values():
        label = label_map[data['label']]
        total_by_label[label] += 1
    
    for data in removed:
        label = label_map[data['label']]
        removed_by_label[label] += 1
    
    for label in ['positive', 'neutral', 'negative']:
        removed_count = removed_by_label[label]
        total_count = total_by_label[label]
        removed_pct = 100 * removed_count / total_count if total_count > 0 else 0
        print(f"  {label:8s}: {removed_count:4d} / {total_count:5d} ({removed_pct:5.2f}%)")
    
    # Check if text and image predictions agree for removed samples
    print(f"\nPrediction agreement in removed samples:")
    agree_count = 0
    for data in removed:
        text_pred = np.argmax(data['text_probs'])
        image_pred = np.argmax(data['image_probs'])
        if text_pred == image_pred:
            agree_count += 1
    
    print(f"  Text-Image agree: {agree_count} / {len(removed)} ({100*agree_count/len(removed):.2f}%)")
    
    # Check if predictions match true label
    print(f"\nLabel correctness in removed samples:")
    text_correct = 0
    image_correct = 0
    both_correct = 0
    both_wrong = 0
    
    for data in removed:
        text_pred = np.argmax(data['text_probs'])
        image_pred = np.argmax(data['image_probs'])
        true_label = data['label']
        
        text_match = (text_pred == true_label)
        image_match = (image_pred == true_label)
        
        if text_match:
            text_correct += 1
        if image_match:
            image_correct += 1
        if text_match and image_match:
            both_correct += 1
        if not text_match and not image_match:
            both_wrong += 1
    
    print(f"  Text correct:  {text_correct} / {len(removed)} ({100*text_correct/len(removed):.2f}%)")
    print(f"  Image correct: {image_correct} / {len(removed)} ({100*image_correct/len(removed):.2f}%)")
    print(f"  Both correct:  {both_correct} / {len(removed)} ({100*both_correct/len(removed):.2f}%)")
    print(f"  Both wrong:    {both_wrong} / {len(removed)} ({100*both_wrong/len(removed):.2f}%)")
    
    print(f"\n{'='*60}")
    print("Conclusion:")
    print("="*60)
    if text_correct / len(removed) > 0.5:
        print("Most removed samples have CORRECT labels (text model agrees).")
        print("→ Removing them hurts performance (lost useful training data)")
    else:
        print("Most removed samples may have INCORRECT labels.")
        print("→ Consider manual relabeling instead of deletion")


if __name__ == "__main__":
    analyze_removed_samples("data/MVSA_Single/conflict_scores.json", threshold=0.32)
