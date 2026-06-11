import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "Semeval2017_raw" / "GOLD" / "Subtask_A"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "results" / "stage1_semeval_subtask_a_report.json"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"


VALID_LABELS = {"positive", "neutral", "negative"}

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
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

EMOTICON_RE = re.compile(
    r"(?:<3|\^_\^|T_T|-_-|xD|XD|[:;=8][\-o\*\']?[\)\]\(\[dDpP/\:\}\{@\|\\])"
)


def maybe_unescape(text: str) -> str:
    if "\\u" not in text and "\\U" not in text and "\\x" not in text:
        return text

    # Only decode valid escape sequences to avoid warnings like "invalid escape sequence '\m'"
    # when a backslash is followed by a non-escape character.
    def _decode_match(m: re.Match) -> str:
        s = m.group(0)
        try:
            return bytes(s, "utf-8").decode("unicode_escape")
        except Exception:
            return s

    return re.sub(r"(\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}|\\x[0-9a-fA-F]{2})", _decode_match, text)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


@dataclass
class Sample:
    sample_id: str
    label: str
    text: str
    split: str
    source_file: str


def guess_split_from_name(name: str) -> str:
    n = name.lower()
    if "train" in n:
        return "train"
    if "devtest" in n:
        return "devtest"
    if "dev" in n:
        return "dev"
    if "test" in n:
        return "test"
    return "unknown"


def parse_line(line: str) -> Optional[Tuple[str, str, str]]:
    line = line.rstrip("\n\r")
    if not line.strip():
        return None

    parts = line.split("\t")
    if len(parts) >= 3 and parts[1].strip().lower() in VALID_LABELS:
        sid = parts[0].strip()
        label = parts[1].strip().lower()
        text = "\t".join(parts[2:]).strip()
        return sid, label, maybe_unescape(text)

    if len(parts) >= 4 and parts[2].strip().lower() in VALID_LABELS:
        a = parts[0].strip()
        b = parts[1].strip()
        sid = f"{a}_{b}" if b else a
        label = parts[2].strip().lower()
        text = "\t".join(parts[3:]).strip()
        return sid, label, maybe_unescape(text)

    ws = line.strip().split()
    if len(ws) >= 3 and ws[1].strip().lower() in VALID_LABELS:
        sid = ws[0].strip()
        label = ws[1].strip().lower()
        text = " ".join(ws[2:]).strip()
        return sid, label, maybe_unescape(text)

    if len(ws) >= 4 and ws[2].strip().lower() in VALID_LABELS:
        sid = f"{ws[0].strip()}_{ws[1].strip()}"
        label = ws[2].strip().lower()
        text = " ".join(ws[3:]).strip()
        return sid, label, maybe_unescape(text)

    return None


def load_file(path: Path) -> Tuple[List[Sample], Dict[str, int]]:
    stats = {
        "raw_lines": 0,
        "empty_lines": 0,
        "bad_lines": 0,
        "invalid_label_lines": 0,
        "empty_text": 0,
    }
    out: List[Sample] = []
    split = guess_split_from_name(path.name)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["raw_lines"] += 1
            if not line.strip():
                stats["empty_lines"] += 1
                continue
            parsed = parse_line(line)
            if parsed is None:
                stats["bad_lines"] += 1
                continue
            sid, label, text = parsed
            if label not in VALID_LABELS:
                stats["invalid_label_lines"] += 1
                continue
            if not text.strip():
                stats["empty_text"] += 1
            out.append(
                Sample(
                    sample_id=str(sid),
                    label=label,
                    text=text,
                    split=split,
                    source_file=path.name,
                )
            )

    return out, stats


def compute_stats(samples: List[Sample]) -> Dict:
    n = len(samples)
    label_counts = Counter(s.label for s in samples)

    token_lens = [len(s.text.split()) for s in samples if s.text.strip()]
    avg_len = (sum(token_lens) / len(token_lens)) if token_lens else 0.0

    has_url = sum(1 for s in samples if URL_RE.search(s.text))
    has_mention = sum(1 for s in samples if MENTION_RE.search(s.text))
    has_hashtag = sum(1 for s in samples if HASHTAG_RE.search(s.text))

    emoji_lists = [EMOJI_RE.findall(s.text) for s in samples]
    emoji_counts = [len(e) for e in emoji_lists]
    has_emoji = sum(1 for c in emoji_counts if c > 0)
    emoji_counter = Counter()
    for e in emoji_lists:
        emoji_counter.update(e)

    has_emoticon = sum(1 for s in samples if EMOTICON_RE.search(s.text))

    ids = [s.sample_id for s in samples if s.sample_id]
    dup_by_id = sum(c - 1 for c in Counter(ids).values() if c > 1)

    texts_exact = [s.text for s in samples]
    dup_by_text_exact = sum(c - 1 for c in Counter(texts_exact).values() if c > 1)

    texts_norm = [normalize_text(s.text) for s in samples]
    dup_by_text_norm = sum(c - 1 for c in Counter(texts_norm).values() if c > 1)

    def rate(x: int) -> float:
        return (x / n) if n else 0.0

    return {
        "n_samples": n,
        "label_counts": dict(label_counts),
        "label_rates": {k: (v / n if n else 0.0) for k, v in label_counts.items()},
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
        "top_emojis": emoji_counter.most_common(30),
        "has_emoticon": has_emoticon,
        "rate_emoticon": rate(has_emoticon),
        "duplicates": {
            "dup_by_id": dup_by_id,
            "dup_by_text_exact": dup_by_text_exact,
            "dup_by_text_norm": dup_by_text_norm,
        },
    }


def dedup_samples(samples: List[Sample], mode: str) -> Tuple[List[Sample], Dict[str, int]]:
    if mode == "none":
        return samples, {"removed": 0}

    split_priority = {"train": 0, "dev": 1, "devtest": 2, "test": 3, "unknown": 4}

    keyed: Dict[str, Sample] = {}
    removed = 0

    def key_of(s: Sample) -> str:
        if mode == "id":
            return s.sample_id
        if mode == "text_exact":
            return s.text
        if mode == "text_norm":
            return normalize_text(s.text)
        raise ValueError(f"Unknown dedup mode: {mode}")

    for s in sorted(samples, key=lambda x: (split_priority.get(x.split, 99), x.source_file, x.sample_id)):
        k = key_of(s)
        if k in keyed:
            removed += 1
            continue
        keyed[k] = s

    return list(keyed.values()), {"removed": removed}


def write_manifest(samples: Iterable[Sample], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            obj = {
                "id": s.sample_id,
                "label": s.label,
                "text": s.text,
                "split": s.split,
                "source_file": s.source_file,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default=str(DEFAULT_INPUT_DIR))
    ap.add_argument("--report_out", type=str, default=str(DEFAULT_REPORT_PATH))
    ap.add_argument("--manifest_out", type=str, default=str(DEFAULT_MANIFEST_PATH))
    ap.add_argument("--export_manifest", action="store_true")
    ap.add_argument("--dedup", type=str, default="none", choices=["none", "id", "text_exact", "text_norm"]) 
    ap.add_argument("--include_ext", type=str, default=".txt,.tsv")
    ap.add_argument("--file_regex", type=str, default="")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"input_dir not found: {input_dir}")

    exts = [e.strip() for e in str(args.include_ext).split(",") if e.strip()]
    file_re = re.compile(args.file_regex) if args.file_regex else None

    files: List[Path] = []
    for ext in exts:
        files.extend(sorted(input_dir.rglob(f"*{ext}")))
    if file_re is not None:
        files = [p for p in files if file_re.search(p.name)]

    per_file: Dict[str, Dict] = {}
    all_samples: List[Sample] = []
    load_stats: Dict[str, Dict[str, int]] = {}

    for p in files:
        samples, st = load_file(p)
        load_stats[p.name] = st
        all_samples.extend(samples)
        per_file[p.name] = {
            "load_stats": st,
            "stats": compute_stats(samples),
        }

    by_split: Dict[str, List[Sample]] = defaultdict(list)
    for s in all_samples:
        by_split[s.split].append(s)

    deduped, dedup_info = dedup_samples(all_samples, args.dedup)

    report = {
        "input_dir": str(input_dir),
        "n_files": len(files),
        "files": [p.name for p in files],
        "dedup": {"mode": args.dedup, **dedup_info},
        "per_file": per_file,
        "by_split": {k: compute_stats(v) for k, v in sorted(by_split.items())},
        "overall": compute_stats(all_samples),
        "overall_deduped": compute_stats(deduped),
        "load_stats": load_stats,
    }

    report_out = Path(args.report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if args.export_manifest:
        write_manifest(deduped, Path(args.manifest_out))

    print("=" * 80)
    print("Stage1 SemEval Subtask A audit")
    print("=" * 80)
    print(f"Files: {len(files)}")
    print(f"Overall samples (raw valid): {report['overall']['n_samples']}")
    print(f"Overall samples (deduped):   {report['overall_deduped']['n_samples']} (mode={args.dedup})")
    print("Label counts (deduped overall):")
    for k, v in sorted(report["overall_deduped"]["label_counts"].items()):
        print(f"  {k}: {v}")
    print("Emoji/Emoticon coverage (deduped overall):")
    print(f"  unicode_emoji: {report['overall_deduped']['has_emoji']} ({report['overall_deduped']['rate_emoji']*100:.2f}%)")
    print(f"  emoticon:      {report['overall_deduped']['has_emoticon']} ({report['overall_deduped']['rate_emoticon']*100:.2f}%)")
    print("URL/@/# rates (deduped overall):")
    print(f"  url: {report['overall_deduped']['rate_url']*100:.2f}%")
    print(f"  mention: {report['overall_deduped']['rate_mention']*100:.2f}%")
    print(f"  hashtag: {report['overall_deduped']['rate_hashtag']*100:.2f}%")
    print(f"Saved report: {report_out}")
    if args.export_manifest:
        print(f"Saved manifest: {args.manifest_out}")


if __name__ == "__main__":
    main()
