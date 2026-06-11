import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import json
import re
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent


EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]"
)


def _iter_manifest(paths: Sequence[str]):
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def _make_uid(dataset: str, split: str, sid: str) -> str:
    return f"{dataset}:{split}:{sid}"


def _load_embeddings(path: str) -> Tuple[list[str], torch.Tensor, Dict]:
    d = torch.load(path, map_location="cpu")
    ids = [str(x) for x in d.get("ids", [])]
    emb = d.get("emb", None)
    if emb is None:
        raise RuntimeError("Embedding file missing key 'emb'")
    if not isinstance(emb, torch.Tensor):
        emb = torch.tensor(emb)
    meta = d.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    return ids, emb, meta


def _collect_emoji_edges(
    node_ids: List[str],
    manifest_paths: Sequence[str],
    text_field: str,
    min_df: int,
    max_edges: int,
) -> Tuple[List[str], List[List[int]]]:
    uid_to_idx = {uid: i for i, uid in enumerate(node_ids)}
    emoji_to_nodes: Dict[str, List[int]] = {}
    for obj in _iter_manifest(manifest_paths):
        sid = str(obj.get("id", ""))
        split = str(obj.get("split", ""))
        dataset = str(obj.get("dataset", ""))
        if not sid or not split or not dataset:
            continue
        uid = _make_uid(dataset, split, sid)
        if uid not in uid_to_idx:
            continue
        if str(text_field) not in obj:
            continue
        text = str(obj.get(str(text_field), ""))
        if not text:
            continue
        emjs = EMOJI_RE.findall(text)
        if not emjs:
            continue
        node_i = int(uid_to_idx[uid])
        for e in emjs:
            emoji_to_nodes.setdefault(e, []).append(node_i)

    emoji_items = []
    for e, nodes in emoji_to_nodes.items():
        uniq = sorted(set(nodes))
        if len(uniq) < int(min_df):
            continue
        emoji_items.append((e, uniq))

    emoji_items.sort(key=lambda x: (-len(x[1]), x[0]))
    if int(max_edges) > 0:
        emoji_items = emoji_items[: int(max_edges)]

    emoji_list = [x[0] for x in emoji_items]
    emoji_nodes = [x[1] for x in emoji_items]
    return emoji_list, emoji_nodes


def build_knn_hypergraph(
    emb: torch.Tensor,
    k: int,
    threshold: float,
    weight: str,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    X = emb.to(dtype=torch.float32)
    if device:
        X = X.to(device)

    X = torch.nn.functional.normalize(X, dim=1)
    n = int(X.shape[0])
    e = n

    rows = []
    cols = []
    vals = []

    chunk = 1024

    try:
        from tqdm import tqdm  # type: ignore

        it = tqdm(range(0, n, chunk), desc="Build kNN hyperedges", unit="chunk")
    except Exception:
        it = range(0, n, chunk)

    for start in it:
        end = min(n, start + chunk)
        sims = X[start:end] @ X.t()

        for i in range(end - start):
            idx = start + i
            sim_i = sims[i]

            sim_i = sim_i.clone()
            sim_i[idx] = -1.0

            kk = min(int(k), max(1, n - 1))
            top_vals, nbrs = torch.topk(sim_i, k=kk, largest=True)
            keep = top_vals >= float(threshold)
            nbrs = nbrs[keep]
            vals_keep = top_vals[keep]

            rows.append(idx)
            cols.append(idx)
            vals.append(1.0)

            if str(weight) == "binary":
                for j in nbrs.tolist():
                    rows.append(int(j))
                    cols.append(idx)
                    vals.append(1.0)
            elif str(weight) == "cosine":
                for j, w in zip(nbrs.tolist(), vals_keep.detach().cpu().tolist()):
                    rows.append(int(j))
                    cols.append(idx)
                    vals.append(float(w))
            else:
                raise ValueError(f"Unknown weight: {weight}")

    indices = np.vstack([np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)])
    values = np.array(vals, dtype=np.float32)
    shape = (n, e)
    return indices, values, shape


def augment_with_emoji_edges(
    knn_indices: np.ndarray,
    knn_values: np.ndarray,
    knn_shape: Tuple[int, int],
    emoji_nodes: List[List[int]],
    emoji_incidence_weight: float,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], np.ndarray]:
    n, e_knn = int(knn_shape[0]), int(knn_shape[1])
    m = len(emoji_nodes)
    if m == 0:
        edge_types = np.zeros((e_knn,), dtype=np.int64)
        return knn_indices, knn_values, (n, e_knn), edge_types

    rows = knn_indices[0].astype(np.int64).tolist()
    cols = knn_indices[1].astype(np.int64).tolist()
    vals = knn_values.astype(np.float32).tolist()

    base_col = int(e_knn)
    for j, nodes in enumerate(emoji_nodes):
        col = base_col + int(j)
        for r in nodes:
            rows.append(int(r))
            cols.append(int(col))
            vals.append(float(emoji_incidence_weight))

    indices = np.vstack([np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)])
    values = np.array(vals, dtype=np.float32)
    shape = (n, int(e_knn) + int(m))
    edge_types = np.concatenate(
        [np.zeros((int(e_knn),), dtype=np.int64), np.ones((int(m),), dtype=np.int64)], axis=0
    )
    return indices, values, shape, edge_types


def _align_embeddings_by_id(ref_ids: List[str], other_ids: List[str], other_emb: torch.Tensor) -> torch.Tensor:
    if len(other_ids) != int(other_emb.shape[0]):
        raise RuntimeError("other ids/emb length mismatch")

    if ref_ids == other_ids:
        return other_emb

    id_to_row = {str(uid): int(i) for i, uid in enumerate(other_ids)}
    rows = []
    for uid in ref_ids:
        if str(uid) not in id_to_row:
            raise RuntimeError(f"Missing id in other embeddings: {uid}")
        rows.append(int(id_to_row[str(uid)]))
    idx = torch.tensor(rows, dtype=torch.long)
    return other_emb.index_select(0, idx)


def augment_with_image_knn_edges(
    base_indices: np.ndarray,
    base_values: np.ndarray,
    base_shape: Tuple[int, int],
    base_edge_types: np.ndarray,
    img_indices: np.ndarray,
    img_values: np.ndarray,
    img_shape: Tuple[int, int],
    img_incidence_weight: float,
    img_edge_type: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], np.ndarray]:
    n0, e0 = int(base_shape[0]), int(base_shape[1])
    n1, e1 = int(img_shape[0]), int(img_shape[1])
    if n0 != n1:
        raise RuntimeError(f"Image hypergraph N={n1} != base N={n0}")
    if int(base_edge_types.shape[0]) != int(e0):
        raise RuntimeError("base edge_types length mismatch")

    rows0 = base_indices[0].astype(np.int64).tolist()
    cols0 = base_indices[1].astype(np.int64).tolist()
    vals0 = base_values.astype(np.float32).tolist()

    rows1 = img_indices[0].astype(np.int64).tolist()
    cols1 = (img_indices[1].astype(np.int64) + int(e0)).tolist()
    vals1 = (img_values.astype(np.float32) * float(img_incidence_weight)).tolist()

    rows = rows0 + rows1
    cols = cols0 + cols1
    vals = vals0 + vals1

    indices = np.vstack([np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)])
    values = np.array(vals, dtype=np.float32)
    shape = (int(n0), int(e0) + int(e1))
    edge_types = np.concatenate(
        [base_edge_types.astype(np.int64), np.full((int(e1),), int(img_edge_type), dtype=np.int64)], axis=0
    )
    return indices, values, shape, edge_types


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--weight", type=str, default="binary", choices=["binary", "cosine"])
    ap.add_argument("--add_emoji_edges", action="store_true")
    ap.add_argument("--manifest_paths", type=str, default="")
    ap.add_argument("--emoji_text_field", type=str, default="text_with_marker")
    ap.add_argument("--emoji_min_df", type=int, default=2)
    ap.add_argument("--emoji_max_edges", type=int, default=0)
    ap.add_argument("--emoji_incidence_weight", type=float, default=1.0)
    ap.add_argument("--add_image_edges", action="store_true")
    ap.add_argument("--image_emb", type=str, default="")
    ap.add_argument("--image_k", type=int, default=10)
    ap.add_argument("--image_threshold", type=float, default=0.0)
    ap.add_argument("--image_weight", type=str, default="cosine", choices=["binary", "cosine"])
    ap.add_argument("--image_incidence_weight", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    args = ap.parse_args()

    ids, emb, meta = _load_embeddings(str(args.emb))
    if len(ids) != int(emb.shape[0]):
        raise RuntimeError(f"ids length {len(ids)} != emb rows {int(emb.shape[0])}")

    indices, values, shape = build_knn_hypergraph(
        emb=emb,
        k=int(args.k),
        threshold=float(args.threshold),
        weight=str(args.weight),
        device=str(args.device),
    )

    edge_types = np.zeros((int(shape[1]),), dtype=np.int64)
    if bool(args.add_emoji_edges):
        mp = args.manifest_paths.strip() if isinstance(args.manifest_paths, str) else ""
        if mp:
            manifest_paths = [p.strip() for p in mp.split(",") if p.strip()]
        else:
            manifest_paths = [str(x) for x in meta.get("manifest_paths", []) if str(x).strip()]
        if not manifest_paths:
            raise RuntimeError("--add_emoji_edges requires --manifest_paths or emb meta.manifest_paths")

        emoji_list, emoji_nodes = _collect_emoji_edges(
            node_ids=ids,
            manifest_paths=manifest_paths,
            text_field=str(args.emoji_text_field),
            min_df=int(args.emoji_min_df),
            max_edges=int(args.emoji_max_edges),
        )
        indices, values, shape, edge_types = augment_with_emoji_edges(
            knn_indices=indices,
            knn_values=values,
            knn_shape=shape,
            emoji_nodes=emoji_nodes,
            emoji_incidence_weight=float(args.emoji_incidence_weight),
        )

    if bool(args.add_image_edges):
        img_path = args.image_emb.strip() if isinstance(args.image_emb, str) else ""
        if not img_path:
            raise RuntimeError("--add_image_edges requires --image_emb")

        img_ids, img_emb, _img_meta = _load_embeddings(str(img_path))
        img_emb = _align_embeddings_by_id(ids, img_ids, img_emb)

        img_i, img_v, img_shape = build_knn_hypergraph(
            emb=img_emb,
            k=int(args.image_k),
            threshold=float(args.image_threshold),
            weight=str(args.image_weight),
            device=str(args.device),
        )

        indices, values, shape, edge_types = augment_with_image_knn_edges(
            base_indices=indices,
            base_values=values,
            base_shape=shape,
            base_edge_types=edge_types,
            img_indices=img_i,
            img_values=img_v,
            img_shape=img_shape,
            img_incidence_weight=float(args.image_incidence_weight),
            img_edge_type=2,
        )

    out_path = args.out.strip() if isinstance(args.out, str) else ""
    if not out_path:
        out_dir = PROJECT_ROOT / "graphs"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(str(args.emb)).stem
        out_path = str(out_dir / f"H_knn__{stem}__k{int(args.k)}.npz")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_path,
        indices=indices,
        values=values,
        shape=np.array(shape, dtype=np.int64),
        edge_types=edge_types,
    )

    print(f"Saved: {out_path}")
    print(f"Shape: {shape} nnz={len(values)}")


if __name__ == "__main__":
    main()
