#!/usr/bin/env python3
"""
Simple text data augmentation without external dependencies.
Implements basic augmentation techniques:
- Random Swap (RS)
- Random Deletion (RD)
- Random Duplication (duplicate words)
"""
import os
import json
import random
import argparse
from typing import List


def random_swap(words: List[str], n: int) -> List[str]:
    """Randomly swap two words n times"""
    new_words = words.copy()
    for _ in range(n):
        if len(new_words) >= 2:
            idx1 = random.randint(0, len(new_words)-1)
            idx2 = random.randint(0, len(new_words)-1)
            new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
    return new_words


def random_deletion(words: List[str], p: float) -> List[str]:
    """Randomly delete words with probability p"""
    if len(words) == 1:
        return words
    
    new_words = [word for word in words if random.uniform(0, 1) > p]
    
    if len(new_words) == 0:
        return [random.choice(words)]
    
    return new_words


def random_duplication(words: List[str], n: int) -> List[str]:
    """Randomly duplicate n words"""
    new_words = words.copy()
    for _ in range(n):
        if len(new_words) > 0:
            idx = random.randint(0, len(new_words)-1)
            new_words.insert(idx, new_words[idx])
    return new_words


def simple_augment(sentence: str, num_aug: int = 2) -> List[str]:
    """
    Simple data augmentation
    
    Args:
        sentence: input sentence
        num_aug: number of augmented sentences to generate
    
    Returns:
        List of augmented sentences
    """
    words = sentence.split()
    num_words = len(words)
    
    if num_words < 3:
        return []
    
    augmented_sentences = []
    
    for _ in range(num_aug):
        # Choose random augmentation
        aug_type = random.choice(['swap', 'delete', 'duplicate'])
        
        if aug_type == 'swap':
            n_swap = max(1, num_words // 5)
            a_words = random_swap(words, n_swap)
        elif aug_type == 'delete':
            p_delete = 0.1
            a_words = random_deletion(words, p_delete)
        else:  # duplicate
            n_dup = max(1, num_words // 10)
            a_words = random_duplication(words, n_dup)
        
        augmented_sentence = ' '.join(a_words)
        if augmented_sentence != sentence:
            augmented_sentences.append(augmented_sentence)
    
    return list(set(augmented_sentences))


def augment_dataset(
    data_dir: str,
    splits_json: str,
    label_path: str,
    output_dir: str,
    num_aug: int = 2
):
    """Augment MVSA dataset"""
    
    # Load splits
    with open(splits_json, 'r', encoding='utf-8') as f:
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
            if lbl in label_map:
                id2label[str(sid)] = label_map[lbl]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'text'), exist_ok=True)
    
    print("="*60)
    print("Simple Data Augmentation for MVSA")
    print("="*60)
    print(f"Input dir: {data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Augmentations per sample: {num_aug}")
    
    stats = {'train': {'original': 0, 'augmented': 0},
             'val': {'original': 0, 'augmented': 0},
             'test': {'original': 0, 'augmented': 0}}
    
    new_splits = {'train': [], 'val': [], 'test': []}
    new_labels = []
    next_id = 100000
    
    for split_name in ['train', 'val', 'test']:
        print(f"\nProcessing {split_name} set...")
        
        should_augment = (split_name == 'train')
        
        for sid in splits[split_name]:
            sid = str(sid)
            
            # Find original text file
            text_path = None
            for split_folder in ['train', 'val', 'test']:
                candidate = os.path.join(data_dir, split_folder, 'text', f'{sid}.txt')
                if os.path.exists(candidate):
                    text_path = candidate
                    break
            
            if not text_path or sid not in id2label:
                continue
            
            # Read original text
            with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
                original_text = f.read().strip()
            
            if not original_text:
                continue
            
            # Copy original
            output_path = os.path.join(output_dir, split_name, 'text', f'{sid}.txt')
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(original_text)
            
            new_splits[split_name].append(sid)
            stats[split_name]['original'] += 1
            
            # Add to new labels
            label_name = ['positive', 'neutral', 'negative'][id2label[sid]]
            new_labels.append(f"{sid}\t{label_name}")
            
            # Augment if needed
            if should_augment:
                augmented_texts = simple_augment(original_text, num_aug=num_aug)
                
                for aug_text in augmented_texts:
                    aug_id = str(next_id)
                    next_id += 1
                    
                    aug_path = os.path.join(output_dir, split_name, 'text', f'{aug_id}.txt')
                    with open(aug_path, 'w', encoding='utf-8') as f:
                        f.write(aug_text)
                    
                    new_splits[split_name].append(aug_id)
                    stats[split_name]['augmented'] += 1
                    
                    # Add augmented label
                    new_labels.append(f"{aug_id}\t{label_name}")
    
    # Save new splits
    output_splits_path = os.path.join(output_dir, 'splits_augmented.json')
    with open(output_splits_path, 'w', encoding='utf-8') as f:
        json.dump(new_splits, f, indent=2)
    
    # Save new labels
    output_label_path = os.path.join(output_dir, 'label.txt')
    with open(output_label_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(new_labels))
    
    print("\n" + "="*60)
    print("Augmentation Statistics")
    print("="*60)
    for split_name in ['train', 'val', 'test']:
        orig = stats[split_name]['original']
        aug = stats[split_name]['augmented']
        total = orig + aug
        print(f"{split_name:5s}: {orig:5d} original + {aug:5d} augmented = {total:5d} total")
    
    print(f"\nNew splits saved to: {output_splits_path}")
    print(f"New labels saved to: {output_label_path}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple augmentation for MVSA")
    parser.add_argument("--data_dir", type=str, default="data/MVSA_Single")
    parser.add_argument("--splits_json", type=str, default="data/MVSA_Single/splits_strat_seed42.json")
    parser.add_argument("--label_path", type=str, default="data/MVSA_Single/label.txt")
    parser.add_argument("--output_dir", type=str, default="data/MVSA_Single_augmented")
    parser.add_argument("--num_aug", type=int, default=2)
    
    args = parser.parse_args()
    
    augment_dataset(
        data_dir=args.data_dir,
        splits_json=args.splits_json,
        label_path=args.label_path,
        output_dir=args.output_dir,
        num_aug=args.num_aug
    )
