"""
Merge test set into train set, create new splits: train_new = train + test, val unchanged.
"""
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load original splits
splits_path = os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_strat_seed42.json")
with open(splits_path, "r") as f:
    splits = json.load(f)

print(f"Original splits:")
print(f"  train: {len(splits['train'])}")
print(f"  val:   {len(splits['val'])}")
print(f"  test:  {len(splits['test'])}")

# Merge train + test
new_train = splits["train"] + splits["test"]
new_splits = {
    "train": new_train,
    "val": splits["val"],
    "test": [],  # empty test set (since we merged it into train)
}

print(f"\nNew splits (train+test merged):")
print(f"  train: {len(new_splits['train'])}")
print(f"  val:   {len(new_splits['val'])}")
print(f"  test:  {len(new_splits['test'])}")

# Save new splits
output_path = os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_train_plus_test.json")
with open(output_path, "w") as f:
    json.dump(new_splits, f, indent=2)

print(f"\nSaved to: {output_path}")
