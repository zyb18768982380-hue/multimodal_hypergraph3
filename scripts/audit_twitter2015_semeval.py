import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "Semeval2017_raw" / "GOLD" / "Subtask_A" / "twitter-2015train-A.txt"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "Semeval2017_raw" / "GOLD" / "Subtask_A" / "twitter-2015test-A.txt"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "audit_twitter2015.json"


VALID_LABELS = {"positive", "neutral", "negative"}


URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")


# Practical emoji coverage regex (not perfect for ZWJ sequences, but good for audit stats)
EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F700-\U0001F77F"  # alchemical symbols
    "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
    "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
    "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    "\U0001FA00-\U0001FAFF"  # Symbols and Pictographs Extended-A
    "\u2600-\u26FF"  # Misc symbols
    "\u2700-\u27BF"  # Dingbats
    "]"
)


def maybe_unescape(text: str) -> str:
    if "\\u" not in text and "\\U" not in text and "\\x" not in text:
        return text
    try:
        return bytes(text, "utf-8").decode("unicode_escape")
    except Exception:
        return text


def normalize_text_for_dups(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


@dataclass
class ParsedSample:
    sample_id: str
    label: str
    text: str


def parse_line(line: str) -> Optional[ParsedSample]:
    line = line.strip("\n\r")
    if not line.strip():
        return None

    parts = line.split("\t")
    if len(parts) >= 3:
        sample_id = parts[0].strip()
        label = parts[1].strip().lower()
        text = "\t".join(parts[2:]).strip()
    else:
        # Fallback: split by whitespace, keep remainder as text
        ws = line.strip().split()
        if len(ws) < 2:
            return None
        if len(ws) == 2:
            sample_id = ""
            label = ws[0].strip().lower()
            text = ws[1].strip()
        else:
            sample_id = ws[0].strip()
            label = ws[1].strip().lower()
            text = " ".join(ws[2:]).strip()

    text = maybe_unescape(text)
    return ParsedSample(sample_id=sample_id, label=label, text=text)


def load_dataset(path: Path) -> Tuple[List[ParsedSample], Dict[str, int]]:
    stats = {"raw_lines": 0, "empty_lines": 0, "bad_lines": 0, "invalid_label_lines": 0}
    samples: List[ParsedSample] = []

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

            if parsed.label not in VALID_LABELS:
                stats["invalid_label_lines"] += 1
                continue

            samples.append(parsed)

    return samples, stats


def stratified_split(samples: List[ParsedSample], dev_ratio: float, seed: int) -> Tuple[List[ParsedSample], List[ParsedSample]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[ParsedSample]] = defaultdict(list)
    for s in samples:
        by_label[s.label].append(s)

    train_out: List[ParsedSample] = []
    dev_out: List[ParsedSample] = []

    for label, group in by_label.items():
        group = list(group)
        rng.shuffle(group)
        n_dev = int(round(len(group) * dev_ratio))
        dev_out.extend(group[:n_dev])
        train_out.extend(group[n_dev:])

    rng.shuffle(train_out)
    rng.shuffle(dev_out)
    return train_out, dev_out


def compute_stats(samples: List[ParsedSample]) -> Dict:
    n = len(samples)
    label_counter = Counter(s.label for s in samples)

    empty_text = [s for s in samples if not s.text.strip()]

    token_lens = [len(s.text.split()) for s in samples if s.text.strip()]
    avg_len = (sum(token_lens) / len(token_lens)) if token_lens else 0.0

    has_url = sum(1 for s in samples if URL_RE.search(s.text))
    has_mention = sum(1 for s in samples if MENTION_RE.search(s.text))
    has_hashtag = sum(1 for s in samples if HASHTAG_RE.search(s.text))

    emoji_lists = [EMOJI_RE.findall(s.text) for s in samples]
    emoji_counts = [len(e) for e in emoji_lists]
    n_has_emoji = sum(1 for c in emoji_counts if c > 0)
    emoji_counter = Counter()
    for e in emoji_lists:
        emoji_counter.update(e)

    # duplicates
    ids = [s.sample_id for s in samples if s.sample_id]
    dup_by_id = sum(c - 1 for c in Counter(ids).values() if c > 1)

    texts_exact = [s.text for s in samples]
    dup_by_text_exact = sum(c - 1 for c in Counter(texts_exact).values() if c > 1)

    texts_norm = [normalize_text_for_dups(s.text) for s in samples]
    dup_by_text_norm = sum(c - 1 for c in Counter(texts_norm).values() if c > 1)

    def rate(x: int) -> float:
        return (x / n) if n else 0.0

    return {
        "n_samples": n,
        "label_counts": dict(label_counter),
        "label_rates": {k: (v / n if n else 0.0) for k, v in label_counter.items()},
        "empty_text": len(empty_text),
        "avg_token_length": avg_len,
        "min_token_length": min(token_lens) if token_lens else 0,
        "max_token_length": max(token_lens) if token_lens else 0,
        "has_url": has_url,
        "has_mention": has_mention,
        "has_hashtag": has_hashtag,
        "rate_url": rate(has_url),
        "rate_mention": rate(has_mention),
        "rate_hashtag": rate(has_hashtag),
        "has_emoji": n_has_emoji,
        "rate_emoji": rate(n_has_emoji),
        "emoji_count_hist": dict(Counter(emoji_counts)),
        "top_emojis": emoji_counter.most_common(30),
        "duplicates": {
            "dup_by_id": dup_by_id,
            "dup_by_text_exact": dup_by_text_exact,
            "dup_by_text_norm": dup_by_text_norm,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument("--test_path", type=str, default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args()

    train_path = Path(args.train_path)
    test_path = Path(args.test_path)
    output_path = Path(args.output)

    if not train_path.exists():
        raise FileNotFoundError(f"train_path not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"test_path not found: {test_path}")

    train_all, train_load_stats = load_dataset(train_path)
    test, test_load_stats = load_dataset(test_path)

    train, dev = stratified_split(train_all, dev_ratio=args.dev_ratio, seed=args.seed)

    report = {
        "dataset": "SemEval Subtask A - Twitter-2015",
        "paths": {"train_path": str(train_path), "test_path": str(test_path)},
        "split_strategy": {"dev_from_train": True, "dev_ratio": args.dev_ratio, "seed": args.seed, "stratified_by": "label"},
        "load_stats": {"train_raw": train_load_stats, "test_raw": test_load_stats},
        "splits": {
            "train": compute_stats(train),
            "dev": compute_stats(dev),
            "test": compute_stats(test),
        },
    }

    # overall aggregation
    overall_samples = train + dev + test
    report["overall"] = compute_stats(overall_samples)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # concise console summary
    print("=" * 80)
    print(report["dataset"])
    print("=" * 80)
    print(f"Train/Dev/Test: {report['splits']['train']['n_samples']}/{report['splits']['dev']['n_samples']}/{report['splits']['test']['n_samples']}")
    print(f"Total: {report['overall']['n_samples']}")
    print("\nLabel counts (overall):")
    for k, v in sorted(report["overall"]["label_counts"].items()):
        print(f"  {k}: {v}")
    print("\nEmoji coverage (overall):")
    print(f"  has_emoji: {report['overall']['has_emoji']} ({report['overall']['rate_emoji']*100:.2f}%)")
    print(f"  top_emojis: {report['overall']['top_emojis'][:10]}")
    print("\nText length (tokens, overall):")
    print(f"  avg/min/max: {report['overall']['avg_token_length']:.2f}/{report['overall']['min_token_length']}/{report['overall']['max_token_length']}")
    print("\nEmpty/duplicates (overall):")
    print(f"  empty_text: {report['overall']['empty_text']}")
    print(f"  dup_by_id: {report['overall']['duplicates']['dup_by_id']}")
    print(f"  dup_by_text_exact: {report['overall']['duplicates']['dup_by_text_exact']}")
    print(f"  dup_by_text_norm: {report['overall']['duplicates']['dup_by_text_norm']}")
    print("\nURL/@/# rates (overall):")
    print(f"  url: {report['overall']['rate_url']*100:.2f}%")
    print(f"  mention: {report['overall']['rate_mention']*100:.2f}%")
    print(f"  hashtag: {report['overall']['rate_hashtag']*100:.2f}%")
    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
