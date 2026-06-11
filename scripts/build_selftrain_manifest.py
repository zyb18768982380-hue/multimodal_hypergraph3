"""根据 pseudo_labels_pool.jsonl 过滤并生成包含 real+pseudo 的新 manifest"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
ORIG_MANIFEST = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"

LABEL_NAMES = {0: "positive", 1: "neutral", 2: "negative"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo_jsonl", type=str, default=str(RESULTS_DIR / "pseudo_labels_pool.jsonl"))
    ap.add_argument("--out_manifest", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest_selftrain.jsonl"))
    ap.add_argument("--min_conf", type=float, default=0.85)
    ap.add_argument("--max_per_class", type=int, default=20000)
    args = ap.parse_args()

    PSEUDO_JSONL = Path(args.pseudo_jsonl)
    OUT_MANIFEST = Path(args.out_manifest)
    MIN_CONF = args.min_conf
    MAX_PER_CLASS = args.max_per_class
    # 1) 读 pseudo
    pseudo = []
    cnt_all = Counter()
    for ln in open(PSEUDO_JSONL, encoding="utf-8"):
        o = json.loads(ln)
        cnt_all[o["hard_label"]] += 1
        if o["max_prob"] >= MIN_CONF:
            pseudo.append(o)
    print(f"Total pool: {sum(cnt_all.values())}, by class: {dict(cnt_all)}")
    print(f"After conf>={MIN_CONF}: {len(pseudo)}")

    # 按置信度倒排，每类取前 MAX_PER_CLASS
    by_class: dict[int, list] = {0: [], 1: [], 2: []}
    for p in sorted(pseudo, key=lambda x: -x["max_prob"]):
        c = int(p["hard_label"])
        if len(by_class[c]) < MAX_PER_CLASS:
            by_class[c].append(p)
    for c in by_class:
        print(f"  class {c} ({LABEL_NAMES[c]}): kept {len(by_class[c])}")
    kept_pseudo = by_class[0] + by_class[1] + by_class[2]

    # 2) 读原 manifest，重写输出
    real_count = Counter()
    with open(OUT_MANIFEST, "w", encoding="utf-8") as fo:
        for ln in open(ORIG_MANIFEST, encoding="utf-8"):
            o = json.loads(ln)
            fo.write(json.dumps(o, ensure_ascii=False) + "\n")
            real_count[o.get("split", "")] += 1
        # 追加 pseudo
        for p in kept_pseudo:
            o = {
                "id": p["id"],
                "text": p["text"],
                "label": LABEL_NAMES[p["hard_label"]],
                "split": "pseudo",
                "source_file": "tweeteval_pool",
                "soft_probs": p["soft_probs"],
                "max_prob": p["max_prob"],
            }
            fo.write(json.dumps(o, ensure_ascii=False) + "\n")

    print(f"\nReal manifest splits: {dict(real_count)}")
    print(f"Pseudo added: {len(kept_pseudo)}")
    print(f"Written: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
