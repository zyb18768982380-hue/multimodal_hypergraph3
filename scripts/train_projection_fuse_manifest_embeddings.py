import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FEATURES_DIR = PROJECT_ROOT / "features"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))


def load_embeddings(path: str) -> Tuple[List[str], torch.Tensor, torch.Tensor, List[str], Dict]:
    p = Path(str(path))
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    if not p.exists():
        candidates = sorted([x.name for x in DEFAULT_FEATURES_DIR.glob("*.pt")])
        cand_str = "\n".join([f"- {c}" for c in candidates[:50]])
        raise FileNotFoundError(
            f"Embedding file not found: {str(p)}\n"
            f"Available features/*.pt candidates (first {min(50, len(candidates))}):\n{cand_str}"
        )

    d = torch.load(str(p), map_location="cpu")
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

    return ids, emb.to(dtype=torch.float32), labels.to(dtype=torch.long), splits, meta


def load_image_embeddings_aligned(image_emb_path: str, ref_ids: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    p = Path(str(image_emb_path))
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    if not p.exists():
        candidates = sorted([x.name for x in DEFAULT_FEATURES_DIR.glob("*.pt")])
        cand_str = "\n".join([f"- {c}" for c in candidates[:50]])
        raise FileNotFoundError(
            f"Image embedding file not found: {str(p)}\n"
            f"Available features/*.pt candidates (first {min(50, len(candidates))}):\n{cand_str}"
        )

    d = torch.load(str(p), map_location="cpu")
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


def _metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro") if y_true else 0.0
    weighted_f1 = f1_score(y_true, y_pred, average="weighted") if y_true else 0.0
    return {"acc": float(acc), "macro_f1": float(macro_f1), "weighted_f1": float(weighted_f1)}


class ProjectionFusionClassifier(nn.Module):
    def __init__(self, img_dim: int, text_dim: int, num_labels: int, dropout: float):
        super().__init__()
        self.W = nn.Linear(int(img_dim), int(text_dim), bias=False)
        self.drop = nn.Dropout(float(dropout))
        self.clf = nn.Linear(int(text_dim), int(num_labels))

    def forward(
        self,
        text: torch.Tensor,
        img: torch.Tensor,
        image_exists: Optional[torch.Tensor],
        lam: float,
    ) -> torch.Tensor:
        z_img = self.W(img)
        if isinstance(image_exists, torch.Tensor):
            m = image_exists.to(device=z_img.device, dtype=z_img.dtype).view(-1, 1)
            z_img = z_img * m
        fused = text + float(lam) * z_img
        fused = F.normalize(fused, dim=1)
        fused = self.drop(fused)
        return self.clf(fused)


@torch.no_grad()
def eval_model(
    model: nn.Module,
    text: torch.Tensor,
    img: torch.Tensor,
    image_exists: Optional[torch.Tensor],
    y: torch.Tensor,
    mask: torch.Tensor,
    lam: float,
    device: str,
) -> Dict[str, float]:
    model.eval()
    idx = torch.nonzero(mask, as_tuple=False).view(-1)
    if idx.numel() == 0:
        return {"loss": 0.0, "acc": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}

    logits = model(
        text=text.index_select(0, idx).to(device),
        img=img.index_select(0, idx).to(device),
        image_exists=image_exists.index_select(0, idx).to(device) if isinstance(image_exists, torch.Tensor) else None,
        lam=float(lam),
    )
    yy = y.index_select(0, idx).to(device)
    loss = F.cross_entropy(logits, yy)

    pred = torch.argmax(logits, dim=-1).detach().cpu().tolist()
    true = yy.detach().cpu().tolist()
    m = _metrics(true, pred)
    m["loss"] = float(loss.detach().cpu().item())
    return m


def export_fused_embeddings(
    out_path: str,
    ids: List[str],
    splits: List[str],
    labels: torch.Tensor,
    meta: Dict,
    text_emb: torch.Tensor,
    img_emb: torch.Tensor,
    image_exists: Optional[torch.Tensor],
    W: nn.Module,
    lam: float,
) -> None:
    W.eval()
    with torch.no_grad():
        z_img = W(img_emb)
        if isinstance(image_exists, torch.Tensor):
            m = image_exists.to(dtype=z_img.dtype).view(-1, 1)
            z_img = z_img * m
        fused = text_emb + float(lam) * z_img
        fused = F.normalize(fused, dim=1).to(dtype=torch.float32).cpu()

    out_meta = dict(meta) if isinstance(meta, dict) else {}
    out_meta["fusion"] = {
        "mode": "proj_sum",
        "lambda": float(lam),
        "normalize": True,
        "projection_ckpt": str(out_meta.get("projection_ckpt", "")),
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ids": list(ids),
            "emb": fused,
            "labels": labels.detach().cpu(),
            "splits": list(splits),
            "meta": out_meta,
        },
        out_path,
    )
    print(f"Saved fused emb: {out_path} | shape={tuple(fused.shape)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text_emb", type=str, required=True)
    ap.add_argument("--image_emb", type=str, required=True)

    ap.add_argument("--train_split", type=str, default="train")
    ap.add_argument("--dev_split", type=str, default="dev")

    ap.add_argument("--lambda_train", type=float, default=0.3)
    ap.add_argument("--export_lambdas", type=str, default="0.1,0.3,1.0")

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--best_metric", type=str, default="macro_f1", choices=["macro_f1", "acc", "weighted_f1"])

    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--ckpt_out", type=str, default="")
    ap.add_argument("--export_dir", type=str, default="")
    ap.add_argument("--export_prefix", type=str, default="")
    ap.add_argument("--export_only", action="store_true")
    ap.add_argument("--load_ckpt", type=str, default="")

    args = ap.parse_args()
    set_seed(int(args.seed))

    ids, text_emb, labels, splits, meta = load_embeddings(str(args.text_emb))
    img_emb_aligned, image_exists = load_image_embeddings_aligned(str(args.image_emb), ref_ids=ids)

    n = int(text_emb.shape[0])
    if int(img_emb_aligned.shape[0]) != n:
        raise RuntimeError("text/img N mismatch after alignment")
    if int(labels.shape[0]) != n:
        raise RuntimeError("labels N mismatch")
    if len(splits) != n:
        raise RuntimeError("splits N mismatch")

    train_mask = torch.tensor([s == str(args.train_split) for s in splits], dtype=torch.bool)
    dev_mask = torch.tensor([s == str(args.dev_split) for s in splits], dtype=torch.bool)
    if int(train_mask.sum().item()) == 0 or int(dev_mask.sum().item()) == 0:
        raise RuntimeError("Empty train/dev mask: check --train_split/--dev_split")

    num_labels = int(labels.max().item()) + 1 if labels.numel() else 0
    if num_labels <= 0:
        raise RuntimeError("Failed to infer num_labels")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    img_dim = int(img_emb_aligned.shape[1])
    text_dim = int(text_emb.shape[1])

    model = ProjectionFusionClassifier(
        img_dim=img_dim,
        text_dim=text_dim,
        num_labels=int(num_labels),
        dropout=float(args.dropout),
    ).to(device)

    ckpt_out = str(args.ckpt_out).strip()
    if not ckpt_out:
        DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_out = str(DEFAULT_MODELS_DIR / f"projW__seed{int(args.seed)}.pth")

    if bool(args.export_only):
        load_ckpt = str(args.load_ckpt).strip()
        if not load_ckpt:
            raise RuntimeError("--export_only requires --load_ckpt")
        ckpt = torch.load(load_ckpt, map_location="cpu")
        state = ckpt.get("model_state_dict", None)
        if state is None:
            raise RuntimeError("Bad ckpt: missing model_state_dict")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"Loaded ckpt strict=False: missing={len(missing)} unexpected={len(unexpected)}")
    else:
        opt = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

        best_val = None
        best_epoch = -1
        bad_epochs = 0

        idx_train = torch.nonzero(train_mask, as_tuple=False).view(-1)
        text_train = text_emb.index_select(0, idx_train).to(device)
        img_train = img_emb_aligned.index_select(0, idx_train).to(device)
        y_train = labels.index_select(0, idx_train).to(device)
        ex_train = image_exists.index_select(0, idx_train).to(device)

        for epoch in range(int(args.epochs)):
            model.train()
            logits = model(
                text=text_train,
                img=img_train,
                image_exists=ex_train,
                lam=float(args.lambda_train),
            )
            loss = F.cross_entropy(logits, y_train)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            dev_m = eval_model(
                model=model,
                text=text_emb,
                img=img_emb_aligned,
                image_exists=image_exists,
                y=labels,
                mask=dev_mask,
                lam=float(args.lambda_train),
                device=device,
            )
            key = str(args.best_metric)
            cur = float(dev_m.get(key, 0.0))
            improved = best_val is None or cur > float(best_val)

            if improved:
                best_val = cur
                best_epoch = int(epoch)
                bad_epochs = 0
                Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": int(epoch),
                        "best_metric": str(args.best_metric),
                        "best_value": float(best_val),
                        "seed": int(args.seed),
                        "text_emb": str(args.text_emb),
                        "image_emb": str(args.image_emb),
                        "lambda_train": float(args.lambda_train),
                    },
                    ckpt_out,
                )
            else:
                bad_epochs += 1

            if epoch % 10 == 0 or epoch == int(args.epochs) - 1:
                print(
                    f"epoch {epoch:04d} | loss {float(loss.detach().cpu().item()):.4f} | "
                    f"dev_{key} {cur:.4f} | best {float(best_val) if best_val is not None else 0.0:.4f} "
                    f"(epoch {best_epoch}) | bad {bad_epochs}/{int(args.patience)}"
                )

            if int(args.patience) > 0 and bad_epochs >= int(args.patience):
                print(f"Early stop at epoch={epoch}, best_epoch={best_epoch}, best_{key}={best_val}")
                break

        ckpt = torch.load(ckpt_out, map_location="cpu")
        state = ckpt.get("model_state_dict", None)
        if state is None:
            raise RuntimeError("Saved ckpt missing model_state_dict")
        model.load_state_dict(state, strict=False)

    export_dir = str(args.export_dir).strip()
    if not export_dir:
        DEFAULT_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        export_dir = str(DEFAULT_FEATURES_DIR)

    export_prefix = str(args.export_prefix).strip()
    if not export_prefix:
        export_prefix = "tombert_twitter__fused_proj_sum"

    lams = []
    for s in str(args.export_lambdas).split(","):
        s = s.strip()
        if not s:
            continue
        lams.append(float(s))
    if not lams:
        raise RuntimeError("No export lambdas parsed from --export_lambdas")

    out_meta = dict(meta) if isinstance(meta, dict) else {}
    out_meta["projection_ckpt"] = str(ckpt_out)

    W = model.W.to("cpu")
    for lam in lams:
        out_path = str(Path(export_dir) / f"{export_prefix}__lam{str(lam).replace('.', 'p')}__seed{int(args.seed)}.pt")
        export_fused_embeddings(
            out_path=out_path,
            ids=ids,
            splits=splits,
            labels=labels,
            meta=out_meta,
            text_emb=text_emb.cpu(),
            img_emb=img_emb_aligned.cpu(),
            image_exists=image_exists.cpu() if isinstance(image_exists, torch.Tensor) else None,
            W=W,
            lam=float(lam),
        )

    print(f"Projection ckpt: {ckpt_out}")
    print("Done.")


if __name__ == "__main__":
    main()