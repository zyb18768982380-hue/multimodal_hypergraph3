import argparse
import json
import os
import re
from typing import List, Tuple

import torch
from tqdm import tqdm) Image-only（CLIP


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _configure_hf_endpoint(hf_endpoint: str | None, use_mirror: bool) -> None:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    elif use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def _tweet_preprocess(text: str) -> str:
    text = re.sub(r"http\S+", "http", text)
    text = re.sub(r"@\w+", "@user", text)
    return text


def _load_text(base_dir: str, split: str, sid: str) -> str:
    path = os.path.join(base_dir, split, "text", f"{sid}.txt")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        t = f.read().strip()
    if not t:
        t = "empty"
    return _tweet_preprocess(t)


def _collect_ids(data_dir: str, splits_json: str) -> List[str]:
    with open(splits_json, "r", encoding="utf-8") as f:
        splits = json.load(f)

    ids: List[str] = []
    seen = set()
    for split in ["train", "val", "test"]:
        for sid in splits.get(split, []):
            sid = str(sid)
            if sid in seen:
                continue
            txt_path = os.path.join(data_dir, split, "text", f"{sid}.txt")
            if os.path.exists(txt_path):
                ids.append(sid)
                seen.add(sid)
    return ids


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits.json"))

    parser.add_argument("--model", type=str, default="cardiffnlp/twitter-roberta-base")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=128)

    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "features", "text_emb_twitter_roberta.pt"))

    parser.add_argument("--hf_mirror", action="store_true")
    parser.add_argument("--hf_endpoint", type=str, default="")
    parser.add_argument("--cache_dir", type=str, default="")
    parser.add_argument("--local_files_only", action="store_true")

    args = parser.parse_args()

    hf_endpoint = args.hf_endpoint.strip() if isinstance(args.hf_endpoint, str) else ""
    _configure_hf_endpoint(hf_endpoint if hf_endpoint else None, args.hf_mirror)

    cache_dir = args.cache_dir.strip() if isinstance(args.cache_dir, str) else ""
    cache_dir = cache_dir if cache_dir else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )
    model = AutoModel.from_pretrained(
        args.model,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()

    ids = _collect_ids(os.path.abspath(args.data_dir), os.path.abspath(args.splits_json))
    print(f"Samples: {len(ids)}")

    embs = []
    for i in tqdm(range(0, len(ids), args.batch_size), desc="Encode", ncols=100):
        batch_ids = ids[i : i + args.batch_size]
        texts = []
        for sid in batch_ids:
            split = "train"
            for s in ["train", "val", "test"]:
                p = os.path.join(args.data_dir, s, "text", f"{sid}.txt")
                if os.path.exists(p):
                    split = s
                    break
            texts.append(_load_text(args.data_dir, split, sid))

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, return_dict=True)
            pooled = _mean_pool(out.last_hidden_state, enc["attention_mask"])
        embs.append(pooled.detach().cpu())

    emb = torch.cat(embs, dim=0)
    torch.save({"ids": ids, "emb": emb}, args.out)
    print(f"Saved: {args.out}")
    print(f"Embeddings: {tuple(emb.shape)}")


if __name__ == "__main__":
    main()
