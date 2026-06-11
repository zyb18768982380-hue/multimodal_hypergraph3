import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "hf_cache"


def _default_manifest_paths(dataset: str) -> List[str]:
    if dataset == "tombert_twitter":
        base = PROJECT_ROOT / "data" / "processed" / "tombert_absa" / "twitter"
    elif dataset == "tombert_twitter2015":
        base = PROJECT_ROOT / "data" / "processed" / "tombert_absa" / "twitter2015"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    return [
        str(base / "manifest_train.jsonl"),
        str(base / "manifest_dev.jsonl"),
        str(base / "manifest_test.jsonl"),
    ]


def _configure_hf_endpoint(hf_endpoint: Optional[str], use_mirror: bool) -> None:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    elif use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def _pool_hidden(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor, pool: str) -> torch.Tensor:
    pool = str(pool)
    if pool == "cls":
        return last_hidden_state[:, 0]
    if pool == "mean":
        m = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
        summed = (last_hidden_state * m).sum(dim=1)
        denom = m.sum(dim=1).clamp(min=1e-6)
        return summed / denom
    raise ValueError(f"Unknown pool: {pool}")


def _iter_manifest(paths: Sequence[str]):
    import json

    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def _make_uid(dataset: str, split: str, sid: str) -> str:
    return f"{dataset}:{split}:{sid}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="tombert_twitter", choices=["tombert_twitter", "tombert_twitter2015"])
    ap.add_argument("--manifest_paths", type=str, default="")
    ap.add_argument("--splits", type=str, default="train,dev,test")
    ap.add_argument("--text_field", type=str, default="text_with_marker")

    ap.add_argument("--model", type=str, default="roberta-base")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"])
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)

    ap.add_argument("--out", type=str, default="")

    ap.add_argument("--hf_mirror", action="store_true")
    ap.add_argument("--hf_endpoint", type=str, default="")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--local_files_only", action="store_true")

    args = ap.parse_args()

    label_semantics = {"negative": 0, "neutral": 1, "positive": 2}

    hf_endpoint = args.hf_endpoint.strip() if isinstance(args.hf_endpoint, str) else ""
    _configure_hf_endpoint(hf_endpoint if hf_endpoint else None, bool(args.hf_mirror))

    if args.manifest_paths.strip():
        manifest_paths = [p.strip() for p in args.manifest_paths.split(",") if p.strip()]
    else:
        manifest_paths = _default_manifest_paths(str(args.dataset))

    splits = {s.strip() for s in str(args.splits).split(",") if s.strip()}

    cache_dir = args.cache_dir.strip() if isinstance(args.cache_dir, str) else ""
    if not cache_dir and DEFAULT_HF_CACHE_DIR.exists():
        cache_dir = str(DEFAULT_HF_CACHE_DIR)
    cache_dir = cache_dir if cache_dir else None

    device = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model),
        use_fast=True,
        cache_dir=cache_dir,
        local_files_only=bool(args.local_files_only),
    )

    items: List[Tuple[str, str, int, str]] = []
    for obj in _iter_manifest(manifest_paths):
        sp = str(obj.get("split", ""))
        if sp not in splits:
            continue
        if str(args.text_field) not in obj:
            continue
        if "label" not in obj:
            continue

        sid = str(obj.get("id", ""))
        uid = _make_uid(str(obj.get("dataset", args.dataset)), sp, sid)
        text = str(obj.get(str(args.text_field), "")).strip()
        if not text:
            continue
        y = int(obj["label"])
        items.append((uid, sp, y, text))

    if not items:
        raise RuntimeError("No samples found in manifests")

    ids = [x[0] for x in items]
    splits_list = [x[1] for x in items]
    labels = torch.tensor([int(x[2]) for x in items], dtype=torch.long)

    num_labels = int(labels.max().item()) + 1 if labels.numel() else 0
    if num_labels <= 0:
        raise RuntimeError("Failed to infer num_labels")

    ckpt_path = args.ckpt.strip() if isinstance(args.ckpt, str) else ""
    ckpt_meta: Dict[str, object] = {}
    if ckpt_path:
        ckpt_obj = torch.load(ckpt_path, map_location="cpu")
        state = ckpt_obj.get("model_state_dict", None) if isinstance(ckpt_obj, dict) else None
        if state is None:
            raise RuntimeError("--ckpt must be a .pth produced by train_text_baseline_manifest.py (missing model_state_dict)")

        clf = AutoModelForSequenceClassification.from_pretrained(
            str(args.model),
            num_labels=int(num_labels),
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        )
        missing, unexpected = clf.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"Loaded ckpt with strict=False: missing={len(missing)} unexpected={len(unexpected)}")
        encoder = getattr(clf, "base_model", None)
        if encoder is None:
            base_prefix = str(getattr(clf, "base_model_prefix", ""))
            encoder = getattr(clf, base_prefix, None) if base_prefix else None
        if encoder is None:
            raise RuntimeError("Failed to locate base encoder from AutoModelForSequenceClassification")
        model = encoder.to(device)

        ckpt_meta = {
            "path": str(ckpt_path),
            "epoch": int(ckpt_obj.get("epoch", 0)) if isinstance(ckpt_obj, dict) else 0,
            "best_metric": str(ckpt_obj.get("best_metric", "")) if isinstance(ckpt_obj, dict) else "",
            "best_value": float(ckpt_obj.get("best_value", 0.0)) if isinstance(ckpt_obj, dict) else 0.0,
            "run_name": str(ckpt_obj.get("run_name", "")) if isinstance(ckpt_obj, dict) else "",
        }
    else:
        model = AutoModel.from_pretrained(
            str(args.model),
            cache_dir=cache_dir,
            local_files_only=bool(args.local_files_only),
        ).to(device)

    model.eval()

    embs: List[torch.Tensor] = []

    try:
        from tqdm import tqdm  # type: ignore

        it = range(0, len(items), int(args.batch_size))
        it = tqdm(it, desc="Encode", unit="batch")
    except Exception:
        it = range(0, len(items), int(args.batch_size))

    for i in it:
        batch = items[i : i + int(args.batch_size)]
        texts = [x[3] for x in batch]

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=int(args.max_length),
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model(**enc)
            last_hidden = getattr(out, "last_hidden_state", None)
            if last_hidden is None:
                raise RuntimeError("Model output does not contain last_hidden_state")
            pooled = _pool_hidden(last_hidden, enc["attention_mask"], str(args.pool))

        embs.append(pooled.detach().cpu())

    emb = torch.cat(embs, dim=0)

    out_path = args.out.strip() if isinstance(args.out, str) else ""
    if not out_path:
        out_dir = PROJECT_ROOT / "features"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_model = str(args.model).replace("/", "_")
        out_path = str(out_dir / f"{args.dataset}__text_{args.text_field}__{safe_model}__{args.pool}.pt")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, object] = {
        "dataset": str(args.dataset),
        "manifest_paths": [str(p) for p in manifest_paths],
        "label_semantics": label_semantics,
        "text_field": str(args.text_field),
        "model": str(args.model),
        "ckpt": ckpt_meta,
        "pool": str(args.pool),
        "max_length": int(args.max_length),
        "tokenizer": {
            "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0)),
            "len": int(len(tokenizer)),
            "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        },
        "versions": {
            "python": __import__("sys").version,
            "torch": str(getattr(torch, "__version__", "")),
            "numpy": str(getattr(np, "__version__", "")),
            "transformers": str(__import__("transformers").__version__),
        },
    }

    torch.save(
        {
            "ids": ids,
            "emb": emb,
            "labels": labels,
            "splits": splits_list,
            "meta": meta,
        },
        out_path,
    )

    print(f"Saved: {out_path}")
    print(f"Embeddings: {tuple(emb.shape)}")


if __name__ == "__main__":
    main()
