"""构建 DAPT 语料：s140 + tweeteval pool + semeval train text 混合采样，做轻量清洗。"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

URL_RE = re.compile(r"https?://\S+|www\.\S+")
USER_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def clean(t: str) -> str:
    t = t.replace("\u0000", " ").replace("\r", " ").replace("\n", " ")
    # 保留 emoji / 标点，仅做温和清洗
    t = URL_RE.sub("http", t)
    t = USER_RE.sub("@user", t)
    t = WS_RE.sub(" ", t).strip()
    return t


def read_text_lines(path: Path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip().strip('"')
            if len(s) >= 10 and len(s) <= 500:
                yield s


def read_manifest_texts(path: Path):
    with open(path, encoding="utf-8") as f:
        for ln in f:
            try:
                o = json.loads(ln)
                s = o.get("text", "").strip()
                if len(s) >= 10 and len(s) <= 500:
                    yield s
            except Exception:
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "dapt_corpus_100k.txt"))
    ap.add_argument("--n_s140", type=int, default=80000)
    ap.add_argument("--n_tweeteval", type=int, default=15000)
    ap.add_argument("--n_semeval", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    def sample_from(iter_fn, k: int) -> list[str]:
        # reservoir sample
        res: list[str] = []
        for i, s in enumerate(iter_fn):
            if len(res) < k:
                res.append(s)
            else:
                j = rng.randint(0, i)
                if j < k:
                    res[j] = s
        return res

    print("Sampling s140 ...")
    s140 = sample_from(read_text_lines(PROJECT_ROOT / "data" / "external" / "sentiment140" / "s140_clean.txt"), args.n_s140)
    print(f"  s140: {len(s140)}")

    print("Sampling tweeteval sentiment ...")
    te_paths = [
        PROJECT_ROOT / "data" / "tweeteval-main" / "sentiment" / "train_text.txt",
        PROJECT_ROOT / "data" / "tweeteval-main" / "emoji" / "train_text.txt",
        PROJECT_ROOT / "data" / "tweeteval-main" / "offensive" / "train_text.txt",
    ]
    te_all = []
    for p in te_paths:
        if p.exists():
            te_all.extend(list(read_text_lines(p)))
    rng.shuffle(te_all)
    te = te_all[: args.n_tweeteval]
    print(f"  tweeteval: {len(te)}")

    print("Sampling semeval train text ...")
    se = []
    mpath = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"
    if mpath.exists():
        se = list(read_manifest_texts(mpath))
    rng.shuffle(se)
    se = se[: args.n_semeval]
    print(f"  semeval: {len(se)}")

    merged = s140 + te + se
    rng.shuffle(merged)

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        for s in merged:
            c = clean(s)
            if len(c) >= 10:
                f.write(c + "\n")
    print(f"Wrote {len(merged)} lines -> {outp}")


if __name__ == "__main__":
    main()
