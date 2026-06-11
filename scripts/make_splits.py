import argparse
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_labels(label_path: str) -> dict:
    label_map = {"positive": 0, "neutral": 1, "negative": 2}
    id2label: dict = {}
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
            id2label[str(sid)] = int(label_map[lbl])
    return id2label


def _list_ids_in_folder(data_dir: str, split: str) -> list[str]:
    out: list[str] = []
    text_dir = os.path.join(data_dir, split, "text")
    if os.path.exists(text_dir):
        for fname in os.listdir(text_dir):
            fid = os.path.splitext(fname)[0]
            out.append(str(fid))
    return out


def _exists_any_ext(base: str, exts: list[str]) -> bool:
    for ext in exts:
        if os.path.exists(base + ext):
            return True
    return False


def _collect_available_ids(data_dir: str) -> list[str]:
    ids: set[str] = set()
    for split in ["train", "val", "test"]:
        for sid in _list_ids_in_folder(data_dir, split):
            ids.add(str(sid))
    out = sorted(ids)
    return out


def _filter_ids_with_files(data_dir: str, ids: list[str]) -> list[str]:
    kept: list[str] = []
    for sid in ids:
        ok_text = False
        ok_img = False
        for split in ["train", "val", "test"]:
            if not ok_text:
                ok_text = _exists_any_ext(os.path.join(data_dir, split, "text", sid), [".txt"])
            if not ok_img:
                ok_img = _exists_any_ext(os.path.join(data_dir, split, "images", sid), [".jpg", ".png", ".jpeg"])
            if ok_text and ok_img:
                break
        if ok_text and ok_img:
            kept.append(sid)
    return kept


def _label_dist(ids: list[str], id2label: dict) -> dict:
    dist = {0: 0, 1: 0, 2: 0}
    for sid in ids:
        y = id2label.get(str(sid), None)
        if y is None:
            continue
        dist[int(y)] += 1
    return dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join(BASE_DIR, "data", "MVSA_Single"))
    parser.add_argument("--label_path", type=str, default=os.path.join(BASE_DIR, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--out_path", type=str, default=os.path.join(BASE_DIR, "data", "MVSA_Single", "splits.json"))
    parser.add_argument("--mode", type=str, default="folder", choices=["folder", "stratified"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    label_path = os.path.abspath(args.label_path)
    out_path = os.path.abspath(args.out_path)

    if str(args.mode) == "folder":
        splits = {"train": [], "val": [], "test": []}
        for split in ["train", "val", "test"]:
            splits[split] = _list_ids_in_folder(data_dir, split)
    else:
        id2label = _read_labels(label_path)
        all_ids = _collect_available_ids(data_dir)
        all_ids = [sid for sid in all_ids if str(sid) in id2label]
        all_ids = _filter_ids_with_files(data_dir, all_ids)

        y = np.array([int(id2label[str(sid)]) for sid in all_ids], dtype=np.int64)
        test_ratio = float(args.test_ratio)
        val_ratio = float(args.val_ratio)
        if test_ratio <= 0 or test_ratio >= 1:
            raise ValueError("test_ratio must be in (0,1)")
        if val_ratio <= 0 or val_ratio >= 1:
            raise ValueError("val_ratio must be in (0,1)")
        if test_ratio + val_ratio >= 1:
            raise ValueError("val_ratio + test_ratio must be < 1")

        ids_tmp, ids_test, y_tmp, _ = train_test_split(
            all_ids,
            y,
            test_size=test_ratio,
            random_state=int(args.seed),
            stratify=y,
        )
        val_size_rel = val_ratio / (1.0 - test_ratio)
        ids_train, ids_val, _, _ = train_test_split(
            ids_tmp,
            y_tmp,
            test_size=val_size_rel,
            random_state=int(args.seed),
            stratify=y_tmp,
        )
        splits = {
            "train": [str(x) for x in ids_train],
            "val": [str(x) for x in ids_val],
            "test": [str(x) for x in ids_test],
        }

        print("Label dist:")
        print(f"train: {_label_dist(splits['train'], id2label)}")
        print(f"val:   {_label_dist(splits['val'], id2label)}")
        print(f"test:  {_label_dist(splits['test'], id2label)}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print(f"Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
    print(f"保存至: {out_path}")


if __name__ == "__main__":
    main()