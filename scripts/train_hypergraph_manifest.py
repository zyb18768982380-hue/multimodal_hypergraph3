import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))


def load_embeddings(path: str) -> Tuple[List[str], torch.Tensor, torch.Tensor, List[str], Dict]:
    d = torch.load(path, map_location="cpu")
    ids = [str(x) for x in d.get("ids", [])]
    emb = d.get("emb", None)
    if emb is None:
        raise RuntimeError("Embedding file missing key 'emb'")
    if not isinstance(emb, torch.Tensor):
        emb = torch.tensor(emb)
    labels = d.get("labels", None)
    if labels is None:
        raise RuntimeError("Embedding file missing key 'labels'")
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels)
    splits = [str(x) for x in d.get("splits", [])]
    meta = d.get("meta", {})
    if len(ids) != int(emb.shape[0]) or len(ids) != len(splits) or len(ids) != int(labels.shape[0]):
        raise RuntimeError("ids/emb/labels/splits length mismatch")
    return ids, emb, labels.to(dtype=torch.long), splits, meta


def load_hypergraph(npz_path: str) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], Optional[np.ndarray]]:
    arr = np.load(npz_path, allow_pickle=True)
    indices = arr["indices"]
    values = arr["values"]
    shape = tuple(arr["shape"].tolist()) if hasattr(arr["shape"], "tolist") else tuple(arr["shape"])
    edge_types = None
    if "edge_types" in getattr(arr, "files", []):
        edge_types = arr["edge_types"].astype(np.int64)
    return indices, values, shape, edge_types


def load_image_exists_mask(image_emb_path: str, ref_ids: List[str]) -> torch.Tensor:
    d = torch.load(image_emb_path, map_location="cpu")
    ids = [str(x) for x in d.get("ids", [])]
    ex = d.get("image_exists", None)
    if ex is None:
        raise RuntimeError("Image embedding file missing key 'image_exists'")
    if not isinstance(ex, torch.Tensor):
        ex = torch.tensor(ex)
    ex = ex.to(dtype=torch.float32).view(-1)
    if len(ids) != int(ex.shape[0]):
        raise RuntimeError("image_exists length mismatch")

    if ids == ref_ids:
        return (ex > 0).to(dtype=torch.float32)

    id_to_row = {str(uid): int(i) for i, uid in enumerate(ids)}
    rows = []
    for uid in ref_ids:
        if str(uid) not in id_to_row:
            raise RuntimeError(f"Missing id in image embeddings: {uid}")
        rows.append(int(id_to_row[str(uid)]))
    idx = torch.tensor(rows, dtype=torch.long)
    aligned = ex.index_select(0, idx)
    return (aligned > 0).to(dtype=torch.float32)


def load_image_embeddings_aligned(image_emb_path: str, ref_ids: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    d = torch.load(image_emb_path, map_location="cpu")
    ids = [str(x) for x in d.get("ids", [])]

    emb = d.get("emb", None)
    if emb is None:
        raise RuntimeError("Image embedding file missing key 'emb'")
    if not isinstance(emb, torch.Tensor):
        emb = torch.tensor(emb)
    emb = emb.to(dtype=torch.float32)
    if len(ids) != int(emb.shape[0]):
        raise RuntimeError("image ids/emb length mismatch")

    ex = d.get("image_exists", None)
    if ex is None:
        raise RuntimeError("Image embedding file missing key 'image_exists'")
    if not isinstance(ex, torch.Tensor):
        ex = torch.tensor(ex)
    ex = ex.to(dtype=torch.float32).view(-1)
    if int(ex.shape[0]) != int(emb.shape[0]):
        raise RuntimeError("image_exists/emb length mismatch")

    if ids == ref_ids:
        return emb, (ex > 0).to(dtype=torch.float32)

    id_to_row = {str(uid): int(i) for i, uid in enumerate(ids)}
    rows = []
    for uid in ref_ids:
        if str(uid) not in id_to_row:
            raise RuntimeError(f"Missing id in image embeddings: {uid}")
        rows.append(int(id_to_row[str(uid)]))
    idx = torch.tensor(rows, dtype=torch.long)
    emb_aligned = emb.index_select(0, idx)
    ex_aligned = ex.index_select(0, idx)
    return emb_aligned, (ex_aligned > 0).to(dtype=torch.float32)


def split_hypergraph_by_edge_type(
    indices: np.ndarray,
    values: np.ndarray,
    shape: Tuple[int, int],
    edge_types: np.ndarray,
    keep_type: int,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    n, e = int(shape[0]), int(shape[1])
    if int(edge_types.shape[0]) != int(e):
        raise RuntimeError("edge_types length mismatch")

    edge_types = edge_types.astype(np.int64)
    keep_edges = edge_types == int(keep_type)
    old_to_new = -np.ones((e,), dtype=np.int64)
    old_ids = np.nonzero(keep_edges)[0]
    old_to_new[old_ids] = np.arange(old_ids.shape[0], dtype=np.int64)

    cols_old = indices[1].astype(np.int64)
    keep_entries = keep_edges[cols_old]
    if keep_entries.sum() == 0:
        out_idx = np.zeros((2, 0), dtype=np.int64)
        out_val = np.zeros((0,), dtype=np.float32)
        return out_idx, out_val, (n, int(old_ids.shape[0]))

    rows = indices[0].astype(np.int64)[keep_entries]
    cols = old_to_new[cols_old[keep_entries]]
    vals = values.astype(np.float32)[keep_entries]

    out_idx = np.vstack([rows, cols]).astype(np.int64)
    out_val = vals.astype(np.float32)
    out_shape = (n, int(old_ids.shape[0]))
    return out_idx, out_val, out_shape


def build_sparse_H(indices: np.ndarray, values: np.ndarray, shape: Tuple[int, int], device: str):
    idx = np.vstack([indices[0], indices[1]]).astype(np.int64)
    val = values.astype(np.float32)
    H = torch.sparse_coo_tensor(
        torch.from_numpy(idx),
        torch.from_numpy(val),
        size=(int(shape[0]), int(shape[1])),
        dtype=torch.float32,
    ).coalesce()
    H = H.to(device)
    Dv = torch.sparse.sum(H, dim=1).to_dense().clamp(min=1.0)
    De = torch.sparse.sum(H, dim=0).to_dense().clamp(min=1.0)
    return H, Dv, De


class HypergraphConv(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        H: torch.Tensor,
        Dv: torch.Tensor,
        De: torch.Tensor,
        dropout: float,
        H_emoji: Optional[torch.Tensor] = None,
        Dv_emoji: Optional[torch.Tensor] = None,
        De_emoji: Optional[torch.Tensor] = None,
        emoji_gate: str = "none",
        emoji_gate_fixed: float = 1.0,
        emoji_gate_init_log_scale: float = 0.0,
        H_img: Optional[torch.Tensor] = None,
        Dv_img: Optional[torch.Tensor] = None,
        De_img: Optional[torch.Tensor] = None,
        image_gate: str = "none",
        image_gate_fixed: float = 1.0,
        image_gate_init_log_scale: float = 0.0,
        image_exists_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.lin = nn.Linear(int(in_dim), int(out_dim))
        self.drop = nn.Dropout(float(dropout))
        self.H = H
        self.Dv = Dv
        self.De = De

        self.H_emoji = H_emoji
        self.Dv_emoji = Dv_emoji
        self.De_emoji = De_emoji
        self.emoji_gate = str(emoji_gate)
        self.emoji_gate_fixed = float(emoji_gate_fixed)
        if self.H_emoji is not None and self.emoji_gate == "learned":
            self.emoji_log_scale = nn.Parameter(torch.tensor(float(emoji_gate_init_log_scale)))
        else:
            self.emoji_log_scale = None

        self.H_img = H_img
        self.Dv_img = Dv_img
        self.De_img = De_img
        self.image_gate = str(image_gate)
        self.image_gate_fixed = float(image_gate_fixed)
        if self.H_img is not None and self.image_gate == "learned":
            self.image_log_scale = nn.Parameter(torch.tensor(float(image_gate_init_log_scale)))
        else:
            self.image_log_scale = None

        if image_exists_mask is not None:
            self.register_buffer("image_exists_mask", image_exists_mask.to(dtype=torch.float32).view(-1), persistent=False)
        else:
            self.image_exists_mask = None

    def _prop(self, H: torch.Tensor, Dv: torch.Tensor, De: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        y = torch.sparse.mm(H.transpose(0, 1), X)
        y = y / De.unsqueeze(1)
        z = torch.sparse.mm(H, y)
        z = z / Dv.unsqueeze(1)
        return z

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = self.drop(X)
        z = self._prop(self.H, self.Dv, self.De, X)

        if self.H_emoji is not None and self.Dv_emoji is not None and self.De_emoji is not None:
            if self.emoji_gate != "none":
                z_emoji = self._prop(self.H_emoji, self.Dv_emoji, self.De_emoji, X)
                if self.emoji_gate == "fixed":
                    g = torch.tensor(self.emoji_gate_fixed, dtype=z.dtype, device=z.device)
                elif self.emoji_gate == "learned":
                    if self.emoji_log_scale is None:
                        raise RuntimeError("emoji_log_scale is None")
                    g = torch.exp(self.emoji_log_scale.to(device=z.device, dtype=z.dtype))
                else:
                    raise ValueError(f"Unknown emoji_gate: {self.emoji_gate}")
                z = z + g * z_emoji

        if self.H_img is not None and self.Dv_img is not None and self.De_img is not None:
            if self.image_gate != "none":
                z_img = self._prop(self.H_img, self.Dv_img, self.De_img, X)
                if isinstance(self.image_exists_mask, torch.Tensor):
                    m = self.image_exists_mask.to(device=z_img.device, dtype=z_img.dtype)
                    z_img = z_img * m.unsqueeze(1)

                if self.image_gate == "fixed":
                    g = torch.tensor(self.image_gate_fixed, dtype=z.dtype, device=z.device)
                elif self.image_gate == "learned":
                    if self.image_log_scale is None:
                        raise RuntimeError("image_log_scale is None")
                    g = torch.exp(self.image_log_scale.to(device=z.device, dtype=z.dtype))
                else:
                    raise ValueError(f"Unknown image_gate: {self.image_gate}")
                z = z + g * z_img

        return torch.relu(self.lin(z))


class TextHypergraphClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        num_labels: int,
        H: torch.Tensor,
        Dv: torch.Tensor,
        De: torch.Tensor,
        num_layers: int,
        dropout: float,
        H_emoji: Optional[torch.Tensor] = None,
        Dv_emoji: Optional[torch.Tensor] = None,
        De_emoji: Optional[torch.Tensor] = None,
        emoji_gate: str = "none",
        emoji_gate_fixed: float = 1.0,
        emoji_gate_init_log_scale: float = 0.0,
        H_img: Optional[torch.Tensor] = None,
        Dv_img: Optional[torch.Tensor] = None,
        De_img: Optional[torch.Tensor] = None,
        image_gate: str = "none",
        image_gate_fixed: float = 1.0,
        image_gate_init_log_scale: float = 0.0,
        image_exists_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.proj = nn.Linear(int(in_dim), int(hidden))
        self.convs = nn.ModuleList(
            [
                HypergraphConv(
                    hidden,
                    hidden,
                    H=H,
                    Dv=Dv,
                    De=De,
                    dropout=dropout,
                    H_emoji=H_emoji,
                    Dv_emoji=Dv_emoji,
                    De_emoji=De_emoji,
                    emoji_gate=emoji_gate,
                    emoji_gate_fixed=emoji_gate_fixed,
                    emoji_gate_init_log_scale=emoji_gate_init_log_scale,
                    H_img=H_img,
                    Dv_img=Dv_img,
                    De_img=De_img,
                    image_gate=image_gate,
                    image_gate_fixed=image_gate_fixed,
                    image_gate_init_log_scale=image_gate_init_log_scale,
                    image_exists_mask=image_exists_mask,
                )
                for _ in range(max(1, int(num_layers)))
            ]
        )
        self.cls = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(hidden) // 2),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden) // 2, int(num_labels)),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.proj(X))
        for conv in self.convs:
            h = conv(h)
        return self.cls(h)


class LateFusionHypergraphClassifier(nn.Module):
    def __init__(
        self,
        in_dim_text: int,
        in_dim_img: int,
        hidden: int,
        num_labels: int,
        H_text: torch.Tensor,
        Dv_text: torch.Tensor,
        De_text: torch.Tensor,
        H_img: torch.Tensor,
        Dv_img: torch.Tensor,
        De_img: torch.Tensor,
        num_layers: int,
        dropout: float,
        alpha_mode: str = "fixed",
        alpha_fixed: float = 0.1,
        image_exists_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.text_model = TextHypergraphClassifier(
            in_dim=in_dim_text,
            hidden=hidden,
            num_labels=num_labels,
            H=H_text,
            Dv=Dv_text,
            De=De_text,
            num_layers=num_layers,
            dropout=dropout,
            H_emoji=None,
            Dv_emoji=None,
            De_emoji=None,
            emoji_gate="none",
            emoji_gate_fixed=1.0,
            emoji_gate_init_log_scale=0.0,
            H_img=None,
            Dv_img=None,
            De_img=None,
            image_gate="none",
            image_gate_fixed=1.0,
            image_gate_init_log_scale=0.0,
            image_exists_mask=None,
        )
        self.img_model = TextHypergraphClassifier(
            in_dim=in_dim_img,
            hidden=hidden,
            num_labels=num_labels,
            H=H_img,
            Dv=Dv_img,
            De=De_img,
            num_layers=num_layers,
            dropout=dropout,
            H_emoji=None,
            Dv_emoji=None,
            De_emoji=None,
            emoji_gate="none",
            emoji_gate_fixed=1.0,
            emoji_gate_init_log_scale=0.0,
            H_img=None,
            Dv_img=None,
            De_img=None,
            image_gate="none",
            image_gate_fixed=1.0,
            image_gate_init_log_scale=0.0,
            image_exists_mask=None,
        )

        self.alpha_mode = str(alpha_mode)
        self.alpha_fixed = float(alpha_fixed)
        if self.alpha_mode == "learned":
            self.alpha_log = nn.Parameter(torch.tensor(math.log(max(1e-6, float(alpha_fixed)))))
        elif self.alpha_mode == "fixed":
            self.alpha_log = None
        else:
            raise ValueError(f"Unknown alpha_mode: {self.alpha_mode}")

        if image_exists_mask is not None:
            self.register_buffer("image_exists_mask", image_exists_mask.to(dtype=torch.float32).view(-1), persistent=False)
        else:
            self.image_exists_mask = None

    def alpha(self) -> torch.Tensor:
        if self.alpha_mode == "fixed":
            return torch.tensor(self.alpha_fixed, device=next(self.parameters()).device)
        if self.alpha_log is None:
            raise RuntimeError("alpha_log is None")
        return torch.exp(self.alpha_log)

    def forward(self, X_text: torch.Tensor, X_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_text = self.text_model(X_text)
        logits_img = self.img_model(X_img)
        if isinstance(self.image_exists_mask, torch.Tensor):
            m = self.image_exists_mask.to(device=logits_img.device, dtype=logits_img.dtype)
            logits_img = logits_img * m.unsqueeze(1)
        logits = logits_text + self.alpha().to(dtype=logits_text.dtype) * logits_img
        return logits, logits_text, logits_img


def _load_teacher_from_ckpt(
    ckpt_path: str,
    in_dim: int,
    num_labels: int,
    H_text: torch.Tensor,
    Dv_text: torch.Tensor,
    De_text: torch.Tensor,
    device: str,
) -> TextHypergraphClassifier:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", None) if isinstance(ckpt, dict) else None
    if state is None:
        raise RuntimeError("teacher_ckpt must be a .pth saved by train_hypergraph_manifest.py (missing model_state_dict)")

    args_d = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    hidden = int(args_d.get("hidden", 256))
    num_layers = int(args_d.get("num_layers", 1))
    dropout = float(args_d.get("dropout", 0.3))

    teacher = TextHypergraphClassifier(
        in_dim=in_dim,
        hidden=hidden,
        num_labels=num_labels,
        H=H_text,
        Dv=Dv_text,
        De=De_text,
        num_layers=num_layers,
        dropout=dropout,
        H_emoji=None,
        Dv_emoji=None,
        De_emoji=None,
        emoji_gate="none",
        emoji_gate_fixed=1.0,
        emoji_gate_init_log_scale=0.0,
        H_img=None,
        Dv_img=None,
        De_img=None,
        image_gate="none",
        image_gate_fixed=1.0,
        image_gate_init_log_scale=0.0,
        image_exists_mask=None,
    )

    missing, unexpected = teacher.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Teacher ckpt incompatible: missing={len(missing)} unexpected={len(unexpected)}")

    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def _kl_distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    t = float(T)
    if t <= 0:
        raise ValueError("T must be > 0")
    s_logp = F.log_softmax(student_logits / t, dim=-1)
    t_p = F.softmax(teacher_logits / t, dim=-1)
    return F.kl_div(s_logp, t_p, reduction="batchmean") * (t * t)


def _metrics(y_true: List[int], y_pred: List[int]) -> Dict:
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro") if y_true else 0.0
    weighted_f1 = f1_score(y_true, y_pred, average="weighted") if y_true else 0.0
    cm = confusion_matrix(y_true, y_pred) if y_true else None
    report = classification_report(y_true, y_pred, digits=4, zero_division=0) if y_true else ""
    return {
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "cm": cm,
        "report": report,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=str, required=True)
    ap.add_argument("--hypergraph", type=str, required=True)

    ap.add_argument("--train_split", type=str, default="train")
    ap.add_argument("--dev_split", type=str, default="dev")
    ap.add_argument("--test_split", type=str, default="test")

    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)

    ap.add_argument("--emoji_gate", type=str, default="none", choices=["none", "fixed", "learned"])
    ap.add_argument("--emoji_gate_fixed", type=float, default=1.0)
    ap.add_argument("--emoji_gate_init_log_scale", type=float, default=0.0)

    ap.add_argument("--image_emb", type=str, default="")
    ap.add_argument("--image_gate", type=str, default="none", choices=["none", "fixed", "learned"])
    ap.add_argument("--image_gate_fixed", type=float, default=1.0)
    ap.add_argument("--image_gate_init_log_scale", type=float, default=0.0)

    ap.add_argument("--fusion_mode", type=str, default="single", choices=["single", "late_fusion"])
    ap.add_argument("--alpha_mode", type=str, default="fixed", choices=["fixed", "learned"])
    ap.add_argument("--alpha_fixed", type=float, default=0.1)
    ap.add_argument("--teacher_ckpt", type=str, default="")
    ap.add_argument("--distill_lambda", type=float, default=0.0)
    ap.add_argument("--distill_T", type=float, default=2.0)

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--patience", type=int, default=10)

    ap.add_argument("--best_metric", type=str, default="macro_f1", choices=["macro_f1", "acc", "weighted_f1"])

    ap.add_argument("--run_name", type=str, default="")
    ap.add_argument("--out_json", type=str, default="")
    ap.add_argument("--save_best", action="store_true")
    ap.add_argument("--models_dir", type=str, default="")

    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    set_seed(int(args.seed))

    ids, emb, labels, splits, meta = load_embeddings(str(args.emb))
    n = int(emb.shape[0])

    train_mask = torch.tensor([s == str(args.train_split) for s in splits], dtype=torch.bool)
    dev_mask = torch.tensor([s == str(args.dev_split) for s in splits], dtype=torch.bool)
    test_mask = torch.tensor([s == str(args.test_split) for s in splits], dtype=torch.bool)

    if int(train_mask.sum().item()) == 0 or int(dev_mask.sum().item()) == 0 or int(test_mask.sum().item()) == 0:
        raise RuntimeError("Empty split mask: check --*_split args")

    num_labels = int(labels.max().item()) + 1 if labels.numel() else 0
    if num_labels <= 0:
        raise RuntimeError("Failed to infer num_labels")

    H_indices, H_values, H_shape, edge_types = load_hypergraph(str(args.hypergraph))
    if tuple(H_shape)[0] != n:
        raise RuntimeError(f"Hypergraph N={H_shape[0]} != emb N={n}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    H_emoji = None
    Dv_emoji = None
    De_emoji = None
    knn_edges = int(H_shape[1])
    emoji_edges = 0

    H_img = None
    Dv_img = None
    De_img = None
    image_edges = 0
    image_exists_mask = None
    image_exists_rate = None

    if edge_types is not None:
        knn_i, knn_v, knn_shape = split_hypergraph_by_edge_type(H_indices, H_values, H_shape, edge_types, keep_type=0)
        emoji_i, emoji_v, emoji_shape = split_hypergraph_by_edge_type(H_indices, H_values, H_shape, edge_types, keep_type=1)
        img_i, img_v, img_shape = split_hypergraph_by_edge_type(H_indices, H_values, H_shape, edge_types, keep_type=2)

        H, Dv, De = build_sparse_H(knn_i, knn_v, knn_shape, device=device)
        knn_edges = int(knn_shape[1])

        emoji_edges = int(emoji_shape[1])
        if emoji_edges > 0 and str(args.emoji_gate) != "none":
            H_emoji, Dv_emoji, De_emoji = build_sparse_H(emoji_i, emoji_v, emoji_shape, device=device)

        image_edges = int(img_shape[1])
        if image_edges > 0 and str(args.image_gate) != "none":
            H_img, Dv_img, De_img = build_sparse_H(img_i, img_v, img_shape, device=device)
    else:
        H, Dv, De = build_sparse_H(H_indices, H_values, H_shape, device=device)

    emb = emb.to(dtype=torch.float32)

    X = emb.to(device)
    y = labels.to(device)
    train_mask = train_mask.to(device)
    dev_mask = dev_mask.to(device)
    test_mask = test_mask.to(device)

    image_emb_path = args.image_emb.strip() if isinstance(args.image_emb, str) else ""
    X_img = None
    if image_emb_path:
        img_emb_aligned, img_exists_aligned = load_image_embeddings_aligned(image_emb_path, ref_ids=ids)
        X_img = img_emb_aligned.to(device)
        image_exists_mask = img_exists_aligned.to(device)
        image_exists_rate = float(image_exists_mask.detach().cpu().mean().item())

    fusion_mode = str(args.fusion_mode)
    if fusion_mode == "single":
        model: nn.Module = TextHypergraphClassifier(
            in_dim=int(X.shape[1]),
            hidden=int(args.hidden),
            num_labels=int(num_labels),
            H=H,
            Dv=Dv,
            De=De,
            num_layers=int(args.num_layers),
            dropout=float(args.dropout),
            H_emoji=H_emoji,
            Dv_emoji=Dv_emoji,
            De_emoji=De_emoji,
            emoji_gate=str(args.emoji_gate),
            emoji_gate_fixed=float(args.emoji_gate_fixed),
            emoji_gate_init_log_scale=float(args.emoji_gate_init_log_scale),
            H_img=H_img,
            Dv_img=Dv_img,
            De_img=De_img,
            image_gate=str(args.image_gate),
            image_gate_fixed=float(args.image_gate_fixed),
            image_gate_init_log_scale=float(args.image_gate_init_log_scale),
            image_exists_mask=image_exists_mask,
        ).to(device)
        teacher = None
    elif fusion_mode == "late_fusion":
        if edge_types is None:
            raise RuntimeError("late_fusion requires hypergraph with edge_types")
        if int(knn_edges) <= 0 or int(image_edges) <= 0:
            raise RuntimeError("late_fusion requires both text knn edges (type=0) and image edges (type=2)")

        if H_img is None or Dv_img is None or De_img is None:
            H_img, Dv_img, De_img = build_sparse_H(img_i, img_v, img_shape, device=device)

        if X_img is None:
            raise RuntimeError("late_fusion requires --image_emb pointing to a CLIP embedding .pt (with keys ids/emb/image_exists)")

        model = LateFusionHypergraphClassifier(
            in_dim_text=int(X.shape[1]),
            in_dim_img=int(X_img.shape[1]),
            hidden=int(args.hidden),
            num_labels=int(num_labels),
            H_text=H,
            Dv_text=Dv,
            De_text=De,
            H_img=H_img,
            Dv_img=Dv_img,
            De_img=De_img,
            num_layers=int(args.num_layers),
            dropout=float(args.dropout),
            alpha_mode=str(args.alpha_mode),
            alpha_fixed=float(args.alpha_fixed),
            image_exists_mask=image_exists_mask,
        ).to(device)

        teacher_ckpt = args.teacher_ckpt.strip() if isinstance(args.teacher_ckpt, str) else ""
        if teacher_ckpt and float(args.distill_lambda) > 0:
            teacher = _load_teacher_from_ckpt(
                teacher_ckpt,
                in_dim=int(X.shape[1]),
                num_labels=int(num_labels),
                H_text=H,
                Dv_text=Dv,
                De_text=De,
                device=device,
            )
        else:
            teacher = None
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    if args.run_name.strip():
        run_name = args.run_name.strip()
    else:
        run_name = f"hg__{Path(str(args.emb)).stem}__{Path(str(args.hypergraph)).stem}__h{int(args.hidden)}__l{int(args.num_layers)}"

    models_dir = args.models_dir.strip() if isinstance(args.models_dir, str) else ""
    if not models_dir:
        models_dir = str(DEFAULT_MODELS_DIR)
    models_dir_p = Path(models_dir)
    models_dir_p.mkdir(parents=True, exist_ok=True)
    best_path = models_dir_p / f"{run_name}__best.pth"

    if args.out_json.strip():
        out_json = Path(args.out_json)
    else:
        DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = DEFAULT_RESULTS_DIR / f"hypergraph__{run_name}.json"

    best_val = None
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    history = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        if fusion_mode == "late_fusion":
            if X_img is None:
                raise RuntimeError("X_img is None")
            logits, _logits_text, _logits_img = model(X, X_img)  # type: ignore[misc]
        else:
            logits = model(X)  # type: ignore[assignment]

        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        if fusion_mode == "late_fusion" and teacher is not None and float(args.distill_lambda) > 0:
            with torch.no_grad():
                t_logits = teacher(X)
            dloss = _kl_distill_loss(logits[train_mask], t_logits[train_mask], T=float(args.distill_T))
            loss = loss + float(args.distill_lambda) * dloss
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            if fusion_mode == "late_fusion":
                if X_img is None:
                    raise RuntimeError("X_img is None")
                logits, _lt, _li = model(X, X_img)  # type: ignore[misc]
            else:
                logits = model(X)  # type: ignore[assignment]
            preds = torch.argmax(logits, dim=-1)
            dev_true = y[dev_mask].detach().cpu().tolist()
            dev_pred = preds[dev_mask].detach().cpu().tolist()
            dev_m = _metrics(dev_true, dev_pred)

        metric_name = str(args.best_metric)
        cur = float(dev_m.get(metric_name, 0.0))
        improved = best_val is None or cur > float(best_val)
        if improved:
            best_val = cur
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = int(epoch)
            epochs_no_improve = 0
            if bool(args.save_best):
                torch.save(
                    {
                        "epoch": int(epoch),
                        "best_metric": metric_name,
                        "best_value": float(best_val),
                        "model_state_dict": best_state,
                        "run_name": str(run_name),
                        "args": vars(args),
                        "meta": meta,
                    },
                    best_path,
                )
        else:
            epochs_no_improve += 1

        history.append(
            {
                "epoch": int(epoch),
                "loss": float(loss.detach().cpu().item()),
                "dev": {
                    "acc": float(dev_m["acc"]),
                    "macro_f1": float(dev_m["macro_f1"]),
                    "weighted_f1": float(dev_m["weighted_f1"]),
                },
                "best_dev": float(best_val) if best_val is not None else None,
            }
        )

        print(
            f"Epoch {epoch:3d} | loss {loss.item():.4f} | dev_acc {dev_m['acc']:.4f} | dev_macro_f1 {dev_m['macro_f1']:.4f} | best_{metric_name} {float(best_val) if best_val is not None else 0.0:.4f}"
        )

        if int(args.patience) > 0 and epochs_no_improve >= int(args.patience):
            print(f"Early stopping: no improvement for {epochs_no_improve} epoch(s) (best {metric_name}={best_val:.4f} at epoch {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    model.eval()
    with torch.no_grad():
        if fusion_mode == "late_fusion":
            if X_img is None:
                raise RuntimeError("X_img is None")
            logits, _lt, _li = model(X, X_img)  # type: ignore[misc]
        else:
            logits = model(X)  # type: ignore[assignment]
        preds = torch.argmax(logits, dim=-1)
        test_true = y[test_mask].detach().cpu().tolist()
        test_pred = preds[test_mask].detach().cpu().tolist()
        test_m = _metrics(test_true, test_pred)

    print("=== Test ===")
    print(f"test_acc {test_m['acc']:.4f} | test_macro_f1 {test_m['macro_f1']:.4f} | test_weighted_f1 {test_m['weighted_f1']:.4f}")

    learned_emoji_scales = []
    learned_image_scales = []
    if str(args.emoji_gate) == "learned":
        for conv in model.convs:
            log_scale = getattr(conv, "emoji_log_scale", None)
            if isinstance(log_scale, torch.Tensor):
                learned_emoji_scales.append(float(torch.exp(log_scale.detach().cpu()).item()))

    if str(args.image_gate) == "learned":
        for conv in model.convs:
            log_scale = getattr(conv, "image_log_scale", None)
            if isinstance(log_scale, torch.Tensor):
                learned_image_scales.append(float(torch.exp(log_scale.detach().cpu()).item()))

    alpha_value = None
    if fusion_mode == "late_fusion":
        try:
            alpha_value = float(getattr(model, "alpha")().detach().cpu().item())  # type: ignore[misc]
        except Exception:
            alpha_value = None

    results = {
        "run_name": str(run_name),
        "emb": str(args.emb),
        "hypergraph": {
            "path": str(args.hypergraph),
            "edge_types": {
                "has_edge_types": bool(edge_types is not None),
                "knn_edges": int(knn_edges),
                "emoji_edges": int(emoji_edges),
                "image_edges": int(image_edges),
            },
        },
        "splits": {
            "train": str(args.train_split),
            "dev": str(args.dev_split),
            "test": str(args.test_split),
        },
        "model": {
            "hidden": int(args.hidden),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "fusion_mode": fusion_mode,
            "alpha": {
                "mode": str(args.alpha_mode),
                "fixed": float(args.alpha_fixed),
                "value": alpha_value,
            },
            "distill": {
                "teacher_ckpt": str(args.teacher_ckpt) if isinstance(args.teacher_ckpt, str) else "",
                "lambda": float(args.distill_lambda),
                "T": float(args.distill_T),
            },
            "emoji_gate": {
                "mode": str(args.emoji_gate),
                "fixed": float(args.emoji_gate_fixed),
                "init_log_scale": float(args.emoji_gate_init_log_scale),
                "learned_scales": learned_emoji_scales,
            },
            "image_gate": {
                "mode": str(args.image_gate),
                "fixed": float(args.image_gate_fixed),
                "init_log_scale": float(args.image_gate_init_log_scale),
                "learned_scales": learned_image_scales,
                "image_emb": str(image_emb_path) if image_emb_path else "",
                "image_exists_rate": image_exists_rate,
            },
        },
        "train": {
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "patience": int(args.patience),
            "best_metric": str(args.best_metric),
            "best_epoch": int(best_epoch),
            "best_dev": float(best_val) if best_val is not None else None,
        },
        "seed": int(args.seed),
        "sizes": {
            "N": int(n),
            "train": int(train_mask.sum().item()),
            "dev": int(dev_mask.sum().item()),
            "test": int(test_mask.sum().item()),
        },
        "history": history,
        "test": {
            "acc": float(test_m["acc"]),
            "macro_f1": float(test_m["macro_f1"]),
            "weighted_f1": float(test_m["weighted_f1"]),
            "cm": test_m["cm"].tolist() if test_m["cm"] is not None else None,
            "report": str(test_m["report"]),
        },
        "meta": meta,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved results: {out_json}")


if __name__ == "__main__":
    main()
