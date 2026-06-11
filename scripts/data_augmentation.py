#!/usr/bin/env python3
"""
Text data augmentation for sentiment classification.
Implements EDA (Easy Data Augmentation) techniques:
- Synonym Replacement (SR)
- Random Insertion (RI)
- Random Swap (RS)
- Random Deletion (RD)
"""
import os
import json
import random
import argparse
from typing import List, Dict
import nltk
from nltk.corpus import wordnet

# Download required NLTK data
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading WordNet...")
    nltk.download('wordnet')
    nltk.download('omw-1.4')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading punkt tokenizer...")
    nltk.download('punkt')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    print("Downloading POS tagger...")
    nltk.download('averaged_perceptron_tagger')


def get_synonyms(word: str) -> List[str]:
    """Get synonyms for a word using WordNet"""
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace('_', ' ')
            if synonym.lower() != word.lower():
                synonyms.add(synonym)
    return list(synonyms)


def synonym_replacement(words: List[str], n: int) -> List[str]:
    """Replace n words with synonyms"""
    new_words = words.copy()
    random_word_list = list(set([word for word in words if word.isalpha()]))
    random.shuffle(random_word_list)
    
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = get_synonyms(random_word)
        if len(synonyms) >= 1:
            synonym = random.choice(synonyms)
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:
            break
    
    return new_words


def random_insertion(words: List[str], n: int) -> List[str]:
    """Randomly insert n synonyms into the sentence"""
    new_words = words.copy()
    for _ in range(n):
        add_word(new_words)
    return new_words


def add_word(new_words: List[str]):
    """Add a random synonym of a random word"""
    synonyms = []
    counter = 0
    while len(synonyms) < 1:
        random_word = new_words[random.randint(0, len(new_words)-1)]
        synonyms = get_synonyms(random_word)
        counter += 1
        if counter >= 10:
            return
    
    random_synonym = random.choice(synonyms)
    random_idx = random.randint(0, len(new_words)-1)
    new_words.insert(random_idx, random_synonym)


def random_swap(words: List[str], n: int) -> List[str]:
    """Randomly swap two words n times"""
    new_words = words.copy()
    for _ in range(n):
        new_words = swap_word(new_words)
    return new_words


def swap_word(new_words: List[str]) -> List[str]:
    """Swap two random words"""
    random_idx_1 = random.randint(0, len(new_words)-1)
    random_idx_2 = random_idx_1
    counter = 0
    while random_idx_2 == random_idx_1:
        random_idx_2 = random.randint(0, len(new_words)-1)
        counter += 1
        if counter > 3:
            return new_words
    
    new_words[random_idx_1], new_words[random_idx_2] = new_words[random_idx_2], new_words[random_idx_1]
    return new_words


def random_deletion(words: List[str], p: float) -> List[str]:
    """Randomly delete words with probability p"""
    if len(words) == 1:
        return words
    
    new_words = []
    for word in words:
        r = random.uniform(0, 1)
        if r > p:
            new_words.append(word)
    
    if len(new_words) == 0:
        rand_int = random.randint(0, len(words)-1)
        return [words[rand_int]]
    
    return new_words


def eda(sentence: str, alpha_sr: float = 0.1, alpha_ri: float = 0.1, 
        alpha_rs: float = 0.1, p_rd: float = 0.1, num_aug: int = 4) -> List[str]:
    """
    Easy Data Augmentation
    
    Args:
        sentence: input sentence
        alpha_sr: percent of words to replace with synonyms
        alpha_ri: percent of words to insert
        alpha_rs: percent of words to swap
        p_rd: probability of deleting each word
        num_aug: number of augmented sentences to generate
    
    Returns:
        List of augmented sentences
    """
    words = sentence.split()
    num_words = len(words)
    
    augmented_sentences = []
    
    if num_words < 3:
        # Too short, just return original
        return [sentence]
    
    # Calculate number of operations
    n_sr = max(1, int(alpha_sr * num_words))
    n_ri = max(1, int(alpha_ri * num_words))
    n_rs = max(1, int(alpha_rs * num_words))
    
    # Generate augmented sentences
    for _ in range(num_aug):
        a_words = words.copy()
        
        # Apply one random augmentation
        aug_type = random.choice(['sr', 'ri', 'rs', 'rd'])
        
        if aug_type == 'sr':
            a_words = synonym_replacement(a_words, n_sr)
        elif aug_type == 'ri':
            a_words = random_insertion(a_words, n_ri)
        elif aug_type == 'rs':
            a_words = random_swap(a_words, n_rs)
        else:  # rd
            a_words = random_deletion(a_words, p_rd)
        
        augmented_sentence = ' '.join(a_words)
        if augmented_sentence != sentence:
            augmented_sentences.append(augmented_sentence)
    
    # Remove duplicates
    augmented_sentences = list(set(augmented_sentences))
    
    return augmented_sentences


def augment_dataset(
    data_dir: str,
    splits_json: str,
    output_dir: str,
    num_aug: int = 2,
    augment_train_only: bool = True
):
    """
    Augment MVSA dataset
    
    Args:
        data_dir: path to MVSA data directory
        splits_json: path to splits JSON file
        output_dir: output directory for augmented data
        num_aug: number of augmented samples per original sample
        augment_train_only: only augment training set
    """
    # Load splits
    with open(splits_json, 'r', encoding='utf-8') as f:
        splits = json.load(f)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'text'), exist_ok=True)
    
    print("="*60)
    print("Data Augmentation for MVSA")
    print("="*60)
    print(f"Input dir: {data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Augmentations per sample: {num_aug}")
    print(f"Augment train only: {augment_train_only}")
    
    stats = {'train': {'original': 0, 'augmented': 0},
             'val': {'original': 0, 'augmented': 0},
             'test': {'original': 0, 'augmented': 0}}
    
    new_splits = {'train': [], 'val': [], 'test': []}
    next_id = 100000  # Start augmented IDs from 100000
    
    for split_name in ['train', 'val', 'test']:
        print(f"\nProcessing {split_name} set...")
        
        should_augment = (split_name == 'train') if augment_train_only else True
        
        for sid in splits[split_name]:
            sid = str(sid)
            
            # Find original text file
            text_path = None
            for split_folder in ['train', 'val', 'test']:
                candidate = os.path.join(data_dir, split_folder, 'text', f'{sid}.txt')
                if os.path.exists(candidate):
                    text_path = candidate
                    break
            
            if not text_path:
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
            
            # Augment if needed
            if should_augment:
                augmented_texts = eda(original_text, num_aug=num_aug)
                
                for aug_text in augmented_texts:
                    aug_id = str(next_id)
                    next_id += 1
                    
                    aug_path = os.path.join(output_dir, split_name, 'text', f'{aug_id}.txt')
                    with open(aug_path, 'w', encoding='utf-8') as f:
                        f.write(aug_text)
                    
                    new_splits[split_name].append(aug_id)
                    stats[split_name]['augmented'] += 1
    
    # Save new splits
    output_splits_path = os.path.join(output_dir, 'splits_augmented.json')
    with open(output_splits_path, 'w', encoding='utf-8') as f:
        json.dump(new_splits, f, indent=2)
    
    print("\n" + "="*60)
    print("Augmentation Statistics")
    print("="*60)
    for split_name in ['train', 'val', 'test']:
        orig = stats[split_name]['original']
        aug = stats[split_name]['augmented']
        total = orig + aug
        print(f"{split_name:5s}: {orig:5d} original + {aug:5d} augmented = {total:5d} total")
    
    print(f"\nNew splits saved to: {output_splits_path}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Augment MVSA dataset using EDA")
    parser.add_argument("--data_dir", type=str, default="data/MVSA_Single",
                       help="Path to MVSA data directory")
    parser.add_argument("--splits_json", type=str, default="data/MVSA_Single/splits_strat_seed42.json",
                       help="Path to splits JSON file")
    parser.add_argument("--output_dir", type=str, default="data/MVSA_Single_augmented",
                       help="Output directory for augmented data")
    parser.add_argument("--num_aug", type=int, default=2,
                       help="Number of augmented samples per original sample")
    parser.add_argument("--augment_train_only", action="store_true", default=True,
                       help="Only augment training set")
    
    args = parser.parse_args()
    
    augment_dataset(
        data_dir=args.data_dir,
        splits_json=args.splits_json,
        output_dir=args.output_dir,
        num_aug=args.num_aug,
        augment_train_only=args.augment_train_only
    )
