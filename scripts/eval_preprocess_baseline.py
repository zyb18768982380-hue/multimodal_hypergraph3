import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_emb(path: str) -> Tuple[List[str], np.ndarray]:
    d = torch.load(path, map_location="cpu")
    ids = [str(x) for x in d["ids"]]
    emb = d["emb"]
    if isinstance(emb, torch.Tensor):
        emb = emb.cpu().numpy()
    return ids, emb


def get_label_scheme(scheme: str) -> Tuple[Dict[str, int], List[str], int]:
    if scheme == "pos_neu_neg":
        label_map = {"positive": 0, "neutral": 1, "negative": 2}
        target_names = ["positive", "neutral", "negative"]
        neg_id = 2
    elif scheme == "neg_neu_pos":
        label_map = {"negative": 0, "neutral": 1, "positive": 2}
        target_names = ["negative", "neutral", "positive"]
        neg_id = 0
    else:
        raise ValueError(f"Unknown label_scheme: {scheme}")
    return label_map, target_names, neg_id


def read_label_map(label_path: str, label_map: Dict[str, int]) -> Dict[str, int]:
    id2label: Dict[str, int] = {}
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


def load_splits(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    return {k: [str(x) for x in v] for k, v in splits.items()}


def split_label_distribution(split_ids: List[str], id2label: Dict[str, int]) -> Dict[int, int]:
    counts = {0: 0, 1: 0, 2: 0}
    for sid in split_ids:
        sid = str(sid)
        if sid in id2label:
            counts[id2label[sid]] += 1
    return counts


def build_feature_matrix(
    ids_text: List[str],
    text_emb: np.ndarray,
    ids_img: List[str],
    img_emb: np.ndarray,
    id2label: Dict[str, int],
    split_ids: List[str],
    mode: str,
    show_progress: bool = False,
    desc: str = "",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    text_idx = {sid: i for i, sid in enumerate(ids_text)}
    img_idx = {sid: i for i, sid in enumerate(ids_img)}

    X_list = []
    y_list = []
    kept = 0
    dropped = 0

    iterator = split_ids
    pbar = None
    if show_progress:
        try:
            from tqdm import tqdm  # type: ignore

            pbar = tqdm(total=len(split_ids), desc=desc if desc else "build", unit="sample")
            iterator = split_ids
        except Exception:
            pbar = None
            iterator = split_ids

    for i, sid in enumerate(iterator):
        if sid not in id2label:
            dropped += 1
            if pbar is not None:
                pbar.update(1)
            elif show_progress and (i == 0 or (i + 1) % 2000 == 0 or (i + 1) == len(split_ids)):
                print(f"{desc}: {i+1}/{len(split_ids)}", file=sys.stderr)
            continue
        if sid not in text_idx or sid not in img_idx:
            dropped += 1
            if pbar is not None:
                pbar.update(1)
            elif show_progress and (i == 0 or (i + 1) % 2000 == 0 or (i + 1) == len(split_ids)):
                print(f"{desc}: {i+1}/{len(split_ids)}", file=sys.stderr)
            continue

        xt = text_emb[text_idx[sid]]
        xi = img_emb[img_idx[sid]]
        if mode == "text":
            feat = xt
        elif mode == "image":
            feat = xi
        elif mode == "concat":
            feat = np.concatenate([xt, xi], axis=0)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        X_list.append(feat)
        y_list.append(id2label[sid])
        kept += 1

        if pbar is not None:
            pbar.update(1)
        elif show_progress and (i == 0 or (i + 1) % 2000 == 0 or (i + 1) == len(split_ids)):
            print(f"{desc}: {i+1}/{len(split_ids)}", file=sys.stderr)

    if pbar is not None:
        pbar.close()

    if kept == 0:
        if mode == "text":
            dim = int(text_emb.shape[1])
        elif mode == "image":
            dim = int(img_emb.shape[1])
        else:
            dim = int(text_emb.shape[1] + img_emb.shape[1])
        return np.zeros((0, dim), dtype=np.float32), np.zeros((0,), dtype=np.int64), {"kept": 0, "dropped": dropped}

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y, {"kept": kept, "dropped": dropped}


def eval_split(name: str, y_true: np.ndarray, y_pred: np.ndarray, target_names: List[str], neg_id: int) -> None:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        zero_division=0,
    )
    print(f"=== {name} ===")
    print(f"acc:      {acc:.4f}")
    print(f"macro_f1: {macro_f1:.4f}")
    print(f"weighted_f1: {weighted_f1:.4f}")
    if 0 <= int(neg_id) < len(p):
        print(f"negative: prec={p[neg_id]:.4f} recall={r[neg_id]:.4f} f1={f1[neg_id]:.4f}")
    print("confusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("report:")
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits.json"))

    parser.add_argument("--text_emb", type=str, default=os.path.join(PROJECT_ROOT, "features", "text_emb.pt"))
    parser.add_argument("--image_emb", type=str, default=os.path.join(PROJECT_ROOT, "features", "image_embeddings.pt"))
    parser.add_argument("--mode", type=str, default="concat", choices=["concat", "text", "image"])

    parser.add_argument("--label_scheme", type=str, default="pos_neu_neg", choices=["pos_neu_neg", "neg_neu_pos"])

    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--class_weight_balanced", action="store_true")
    parser.add_argument("--solver", type=str, default="auto", choices=["auto", "lbfgs", "saga", "liblinear", "newton-cg", "sag"])
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    text_emb_path = os.path.abspath(args.text_emb)
    image_emb_path = os.path.abspath(args.image_emb)
    print(f"Text emb:  {text_emb_path}")
    print(f"Image emb: {image_emb_path}")
    print(f"Mode:      {args.mode}")
    print(f"Label scheme: {args.label_scheme}")

    label_map, target_names, neg_id = get_label_scheme(args.label_scheme)

    id2label = read_label_map(args.label_path, label_map)
    splits = load_splits(args.splits_json)

    for split_name in ["train", "val", "test"]:
        dist = split_label_distribution(splits.get(split_name, []), id2label)
        print(
            f"{split_name} label dist: {target_names[0]}={dist[0]}, {target_names[1]}={dist[1]}, {target_names[2]}={dist[2]}"
        )

    ids_t, t = load_emb(text_emb_path)
    ids_i, v = load_emb(image_emb_path)
    print(f"Loaded text emb shape:  {t.shape}")
    print(f"Loaded image emb shape: {v.shape}")

    X_train, y_train, st_train = build_feature_matrix(
        ids_t,
        t,
        ids_i,
        v,
        id2label,
        splits.get("train", []),
        mode=args.mode,
        show_progress=args.progress,
        desc=f"build {args.mode} train",
    )
    X_val, y_val, st_val = build_feature_matrix(
        ids_t,
        t,
        ids_i,
        v,
        id2label,
        splits.get("val", []),
        mode=args.mode,
        show_progress=args.progress,
        desc=f"build {args.mode} val",
    )
    X_test, y_test, st_test = build_feature_matrix(
        ids_t,
        t,
        ids_i,
        v,
        id2label,
        splits.get("test", []),
        mode=args.mode,
        show_progress=args.progress,
        desc=f"build {args.mode} test",
    )

    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")

    print(f"Align train: kept={st_train['kept']}, dropped={st_train['dropped']}")
    print(f"Align val:   kept={st_val['kept']}, dropped={st_val['dropped']}")
    print(f"Align test:  kept={st_test['kept']}, dropped={st_test['dropped']}")

    if X_train.shape[0] == 0:
        raise RuntimeError("Empty training set after alignment. Check embeddings ids and splits.")

    if args.solver == "auto":
        solver = "saga" if X_train.shape[1] >= 1000 else "lbfgs"
    else:
        solver = args.solver

    base_clf = LogisticRegression(
        max_iter=args.max_iter,
        C=args.C,
        n_jobs=-1,
        random_state=args.seed,
        solver=solver,
        tol=args.tol,
        class_weight="balanced" if args.class_weight_balanced else None,
    )

    if args.standardize:
        clf = make_pipeline(StandardScaler(), base_clf)
    else:
        clf = base_clf

    clf.fit(X_train, y_train)

    pred_train = clf.predict(X_train)
    pred_val = clf.predict(X_val) if X_val.shape[0] else np.array([], dtype=np.int64)
    pred_test = clf.predict(X_test) if X_test.shape[0] else np.array([], dtype=np.int64)

    eval_split("Train", y_train, pred_train, target_names=target_names, neg_id=neg_id)
    if y_val.shape[0]:
        eval_split("Val", y_val, pred_val, target_names=target_names, neg_id=neg_id)
    if y_test.shape[0]:
        eval_split("Test", y_test, pred_test, target_names=target_names, neg_id=neg_id)


if __name__ == "__main__":
    main()
