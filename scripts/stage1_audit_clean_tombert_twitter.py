import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ABSA_DIR = PROJECT_ROOT / "data" / "TomBERT-master" / "absa_data"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "results" / "stage1_tombert_report.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "tombert_absa"

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def build_image_index(image_root: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    if not image_root.exists():
        return idx
    for p in image_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        name = p.name
        if name not in idx:
            idx[name] = p
    return idx


def resolve_image_path(image_root: Path, image_id: str, image_index: Dict[str, Path]) -> Path:
    direct = image_root / image_id
    if direct.exists():
        return direct
    hit = image_index.get(Path(image_id).name)
    if hit is not None:
        return hit
    return direct
MENTION_RE = re.compile(r"(?<!\w)@\w+")
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")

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


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def fill_target(text_with_marker: str, target: str) -> str:
    if "$T$" not in text_with_marker:
        return text_with_marker
    return text_with_marker.replace("$T$", target)


def parse_tsv(path: Path) -> Tuple[List[Dict], Dict[str, int]]:
    stats = {"raw_lines": 0, "bad_lines": 0, "empty_text": 0}
    out: List[Dict] = []

    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        for row in reader:
            stats["raw_lines"] += 1
            if len(row) < 5:
                stats["bad_lines"] += 1
                continue
            idx = row[0].strip()
            label = row[1].strip()
            image_id = row[2].strip()
            text1 = row[3].strip()
            text2 = row[4].strip()

            try:
                y = int(label)
            except Exception:
                stats["bad_lines"] += 1
                continue

            text_filled = fill_target(text1, text2)
            if not text_filled.strip():
                stats["empty_text"] += 1

            out.append(
                {
                    "id": str(idx),
                    "label": y,
                    "image_id": image_id,
                    "text": text_filled,
                    "text_with_marker": text1,
                    "target": text2,
                }
            )

    return out, stats


def compute_stats(samples: List[Dict], image_root: Optional[Path], image_index: Optional[Dict[str, Path]]) -> Dict:
    n = len(samples)
    label_counts = Counter(s["label"] for s in samples)

    token_lens = [len(s["text"].split()) for s in samples if s["text"].strip()]
    avg_len = (sum(token_lens) / len(token_lens)) if token_lens else 0.0

    has_url = sum(1 for s in samples if URL_RE.search(s["text"]))
    has_mention = sum(1 for s in samples if MENTION_RE.search(s["text"]))
    has_hashtag = sum(1 for s in samples if HASHTAG_RE.search(s["text"]))

    emoji_counts = [len(EMOJI_RE.findall(s["text"])) for s in samples]
    has_emoji = sum(1 for c in emoji_counts if c > 0)

    texts_norm = [normalize_text(s["text"]) for s in samples]
    dup_by_text_norm = sum(c - 1 for c in Counter(texts_norm).values() if c > 1)

    img_found = 0
    img_total = 0
    if image_root is not None:
        for s in samples:
            img_total += 1
            ip = resolve_image_path(image_root, s["image_id"], image_index or {})
            if ip.exists():
                img_found += 1

    def rate(x: int) -> float:
        return (x / n) if n else 0.0

    return {
        "n_samples": n,
        "label_counts": dict(label_counts),
        "label_rates": {str(k): (v / n if n else 0.0) for k, v in label_counts.items()},
        "avg_token_length": avg_len,
        "min_token_length": min(token_lens) if token_lens else 0,
        "max_token_length": max(token_lens) if token_lens else 0,
        "has_url": has_url,
        "has_mention": has_mention,
        "has_hashtag": has_hashtag,
        "rate_url": rate(has_url),
        "rate_mention": rate(has_mention),
        "rate_hashtag": rate(has_hashtag),
        "has_emoji": has_emoji,
        "rate_emoji": rate(has_emoji),
        "emoji_count_hist": dict(Counter(emoji_counts)),
        "duplicates": {"dup_by_text_norm": dup_by_text_norm},
        "images": {
            "image_root": str(image_root) if image_root is not None else "",
            "total": img_total,
            "found": img_found,
            "missing": (img_total - img_found) if img_total else 0,
            "found_rate": (img_found / img_total) if img_total else 0.0,
        },
    }


def write_manifest(
    samples: List[Dict],
    out_path: Path,
    split: str,
    dataset: str,
    image_root: Optional[Path],
    image_index: Optional[Dict[str, Path]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            obj = dict(s)
            obj["split"] = split
            obj["dataset"] = dataset
            if image_root is not None:
                ip = resolve_image_path(image_root, s["image_id"], image_index or {})
                obj["image_path"] = str(ip)
                obj["image_exists"] = ip.exists()
            else:
                obj["image_path"] = ""
                obj["image_exists"] = False
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--absa_dir", type=str, default=str(DEFAULT_ABSA_DIR))
    ap.add_argument("--datasets", type=str, default="twitter,twitter2015")
    ap.add_argument("--image_root", type=str, default="")
    ap.add_argument("--report_out", type=str, default=str(DEFAULT_REPORT_PATH))
    ap.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--export_manifest", action="store_true")
    args = ap.parse_args()

    absa_dir = Path(args.absa_dir)
    if not absa_dir.exists():
        raise FileNotFoundError(f"absa_dir not found: {absa_dir}")

    image_root = Path(args.image_root) if args.image_root.strip() else None
    image_index: Optional[Dict[str, Path]] = None
    if image_root is not None:
        image_index = build_image_index(image_root)

    datasets = [d.strip() for d in str(args.datasets).split(",") if d.strip()]

    report: Dict[str, Dict] = {
        "absa_dir": str(absa_dir),
        "datasets": datasets,
        "image_root": str(image_root) if image_root is not None else "",
        "per_dataset": {},
    }

    out_dir = Path(args.out_dir)

    for ds in datasets:
        ds_dir = absa_dir / ds
        if not ds_dir.exists():
            report["per_dataset"][ds] = {"error": f"not found: {ds_dir}"}
            continue

        per_split = {}
        for split in ["train", "dev", "test"]:
            tsv = ds_dir / f"{split}.tsv"
            if not tsv.exists():
                per_split[split] = {"error": f"not found: {tsv}"}
                continue
            samples, st = parse_tsv(tsv)
            per_split[split] = {
                "load_stats": st,
                "stats": compute_stats(samples, image_root, image_index),
            }
            if args.export_manifest:
                manifest_path = out_dir / ds / f"manifest_{split}.jsonl"
                write_manifest(
                    samples,
                    manifest_path,
                    split=split,
                    dataset=ds,
                    image_root=image_root,
                    image_index=image_index,
                )

        report["per_dataset"][ds] = per_split

    report_out = Path(args.report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Stage1 TomBERT absa_data/twitter* audit")
    print("=" * 80)
    print(f"Datasets: {datasets}")
    print(f"Image root: {str(image_root) if image_root is not None else '(not set)'}")
    for ds in datasets:
        if ds not in report["per_dataset"]:
            continue
        ds_rep = report["per_dataset"][ds]
        if "error" in ds_rep:
            print(f"{ds}: {ds_rep['error']}")
            continue
        for split in ["train", "dev", "test"]:
            sp = ds_rep.get(split, {})
            if "error" in sp:
                print(f"{ds}/{split}: {sp['error']}")
                continue
            st = sp["stats"]
            print(f"{ds}/{split}: n={st['n_samples']}, emoji={st['rate_emoji']*100:.2f}%, img_found_rate={st['images']['found_rate']*100:.2f}%")

    print(f"Saved report: {report_out}")
    if args.export_manifest:
        print(f"Saved manifests under: {out_dir}")


if __name__ == "__main__":
    main()
