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


def _load_image(path: str, fallback_size: Tuple[int, int]):
    from PIL import Image

    if not path or not os.path.exists(path):
        return Image.new("RGB", fallback_size, (0, 0, 0)), False

    try:
        with Image.open(path) as img:
            return img.convert("RGB"), True
    except Exception:
        return Image.new("RGB", fallback_size, (0, 0, 0)), False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="tombert_twitter", choices=["tombert_twitter", "tombert_twitter2015"])
    ap.add_argument("--manifest_paths", type=str, default="")
    ap.add_argument("--splits", type=str, default="train,dev,test")
    ap.add_argument("--image_field", type=str, default="image_path")

    ap.add_argument("--clip", type=str, default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch_size", type=int, default=32)

    ap.add_argument("--out", type=str, default="")

    ap.add_argument("--hf_mirror", action="store_true")
    ap.add_argument("--hf_endpoint", type=str, default="")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--local_files_only", action="store_true")

    args = ap.parse_args()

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

    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(
        str(args.clip),
        cache_dir=cache_dir,
        local_files_only=bool(args.local_files_only),
    )
    model = CLIPModel.from_pretrained(
        str(args.clip),
        cache_dir=cache_dir,
        local_files_only=bool(args.local_files_only),
    ).to(device)
    model.eval()

    items: List[Tuple[str, str, int, str]] = []
    for obj in _iter_manifest(manifest_paths):
        sp = str(obj.get("split", ""))
        if sp not in splits:
            continue
        if "label" not in obj:
            continue

        sid = str(obj.get("id", ""))
        dataset = str(obj.get("dataset", args.dataset))
        uid = _make_uid(dataset, sp, sid)
        y = int(obj["label"])
        img_path = str(obj.get(str(args.image_field), "")).strip()
        items.append((uid, sp, y, img_path))

    if not items:
        raise RuntimeError("No samples found in manifests")

    ids = [x[0] for x in items]
    splits_list = [x[1] for x in items]
    labels = torch.tensor([int(x[2]) for x in items], dtype=torch.long)
    img_paths = [x[3] for x in items]

    fallback_size = (224, 224)

    embs: List[torch.Tensor] = []
    exists_list: List[bool] = []

    try:
        from tqdm import tqdm  # type: ignore

        it = range(0, len(items), int(args.batch_size))
        it = tqdm(it, desc="Encode images", unit="batch")
    except Exception:
        it = range(0, len(items), int(args.batch_size))

    with torch.no_grad():
        for i in it:
            batch_paths = img_paths[i : i + int(args.batch_size)]

            imgs = []
            ok_list = []
            for p in batch_paths:
                img, ok = _load_image(p, fallback_size=fallback_size)
                imgs.append(img)
                ok_list.append(bool(ok))

            inputs = processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            feats = model.get_image_features(**inputs)
            feats = feats.detach().cpu()

            embs.append(feats)
            exists_list.extend(ok_list)

    emb = torch.cat(embs, dim=0)

    out_path = args.out.strip() if isinstance(args.out, str) else ""
    if not out_path:
        out_dir = PROJECT_ROOT / "features"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_model = str(args.clip).replace("/", "_")
        out_path = str(out_dir / f"{args.dataset}__image__{safe_model}.pt")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, object] = {
        "dataset": str(args.dataset),
        "manifest_paths": [str(p) for p in manifest_paths],
        "image_field": str(args.image_field),
        "clip": str(args.clip),
        "batch_size": int(args.batch_size),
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
            "image_exists": torch.tensor([1 if x else 0 for x in exists_list], dtype=torch.uint8),
            "meta": meta,
        },
        out_path,
    )

    print(f"Saved: {out_path}")
    print(f"Embeddings: {tuple(emb.shape)}")
    print(f"image_exists_rate: {float(torch.tensor(exists_list, dtype=torch.float32).mean().item()):.4f}")


if __name__ == "__main__":
    main()
