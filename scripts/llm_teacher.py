"""LLM Teacher: 用 Qwen Instruct 模型做 zero/few-shot 三分类，用下一 token 的 logits 做软标签。

输出:
  results/llm_teacher_<TAG>.test_logits.npz  (logits, labels, label_order)
  results/llm_teacher_<TAG>.dev_logits.npz   (可选)

不进行 generate，只取 prompt 末尾下一 token 的 logits 在 ['positive','neutral','negative']
对应 token id 上的取值，构成 3 维 logits。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST = PROJECT_ROOT / "data" / "processed" / "semeval_subtask_a" / "manifest.jsonl"

LABEL_NAMES = ["positive", "neutral", "negative"]
LABEL_TO_ID = {n: i for i, n in enumerate(LABEL_NAMES)}

FEW_SHOT_V2 = [
    # 直接情感
    ("Just got my new iPhone, loving it so far!", "positive"),
    ("The flight was delayed for 3 hours, worst experience ever.", "negative"),
    ("Can't believe how amazing the concert was last night!", "positive"),
    # 新闻/赛事/事件描述 -> neutral（关键弱点）
    ("Mets play the Yankees tomorrow at 7pm at Citi Field.", "neutral"),
    ("Reuters: The bill passed in Senate by a 60-40 vote on Tuesday.", "neutral"),
    ("Big Brother episode airs at 9pm tonight on CBS.", "neutral"),
    ('Shawn\'s 2nd pass of the day put us in the 10th spot. Still have 2 more passes.', "neutral"),
    ("Nigerian media seek to cope with Boko Haram threat http://t.co/abc", "neutral"),
    # 含负面词但中性陈述
    ("June 7-8 Red Sox at Giants. Who's down to go and boo from the 3rd baseline?", "neutral"),
    # 含正面词但中性
    ("Take a bow Paul Dunne, an amateur golfer co-leading the Open after 3rd round.", "neutral"),
    # 否定与讽刺
    ("Yeah right, I totally trust politicians to keep their promises...", "negative"),
    ("This isn't bad, actually quite enjoyable.", "positive"),
    ("Not a fan of this song at all.", "negative"),
    # 隐含情感
    ("Could not be happier with the new update, runs so smooth!", "positive"),
]

SYSTEM_V2 = (
    "You classify the sentiment of a tweet. "
    "Reply with exactly one word from: positive, negative, neutral. "
    "Use neutral for objective news, factual statements, schedules, or descriptions without clear opinion. "
    "Use positive for praise, joy, satisfaction, excitement, or supportive feelings. "
    "Use negative for complaints, anger, sadness, frustration, criticism, or sarcasm with negative intent."
)

# vmin: 极简 zero-shot
SYSTEM_VMIN = (
    "Classify the sentiment of the tweet. Answer with exactly one word: positive, negative, or neutral."
)
FEW_SHOT_VMIN: list[tuple[str, str]] = []

# vrich: 强调反讽/隐含情感 + 不同例子
FEW_SHOT_VRICH = [
    # 强烈情感 - 不同表达
    ("Best birthday ever! Thank you all so much, you made my day <3", "positive"),
    ("ugh.. why does this always happen to me. tired of everything.", "negative"),
    ("Watching my team lose again. fml", "negative"),
    # 反讽
    ("Oh great, another Monday. Just what I needed.", "negative"),
    ("Sure, traffic on a Friday at 5pm, what a SURPRISE.", "negative"),
    ("Wow, brilliant idea genius. /s", "negative"),
    # 隐含正面（夸奖他人）
    ("Hats off to the firefighters who saved the family today. True heroes.", "positive"),
    ("Beyonce's new album is fire 🔥🔥", "positive"),
    # 描述/客观陈述 -> neutral
    ("New trailer for Avengers drops tomorrow at 9am EST.", "neutral"),
    ("BREAKING: Magnitude 5.4 earthquake recorded off the coast of Japan.", "neutral"),
    ("Conference call moved to Thursday 3pm.", "neutral"),
    ("My flight lands at JFK around 6.", "neutral"),
    # 混合 / 转折
    ("Loved the food but the service was painfully slow.", "negative"),
    ("Movie was OK, expected more after the trailer.", "negative"),
    # 模糊但积极
    ("Just finished my morning run! Feeling refreshed ☀️", "positive"),
]
SYSTEM_VRICH = (
    "You are a sentiment annotator for tweets. Output exactly one word: positive, negative, or neutral. "
    "Pay careful attention to: (1) sarcasm/irony — surface positive words used mockingly are negative; "
    "(2) implicit emotion — admiration, gratitude, disappointment without explicit emotion words; "
    "(3) objective news, schedules, or factual statements — these are neutral even if they contain "
    "intense vocabulary like 'killed', 'win', 'breaking'; (4) mixed reviews — judge by the dominant tone."
)


PROMPT_REGISTRY = {
    "v2": (SYSTEM_V2, FEW_SHOT_V2),
    "vmin": (SYSTEM_VMIN, FEW_SHOT_VMIN),
    "vrich": (SYSTEM_VRICH, FEW_SHOT_VRICH),
}


def load_split(split: str):
    items = []
    for ln in open(MANIFEST, encoding="utf-8"):
        o = json.loads(ln)
        if o.get("split") == split:
            items.append(o)
    return items


def build_prompt(tokenizer, tweet: str, system: str, few_shot) -> str:
    msgs = [{"role": "system", "content": system}]
    for t, y in few_shot:
        msgs.append({"role": "user", "content": f'Tweet: "{t}"'})
        msgs.append({"role": "assistant", "content": y})
    msgs.append({"role": "user", "content": f'Tweet: "{tweet}"'})
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text


def find_label_token_ids(tokenizer):
    """对每个 label 找其作为助手回复首 token 的 id 集合。"""
    ids = {}
    for name in LABEL_NAMES:
        # 尝试不同前缀（带空格 / 不带）
        cand = []
        for s in [name, " " + name, name.capitalize(), " " + name.capitalize()]:
            tids = tokenizer.encode(s, add_special_tokens=False)
            if tids:
                cand.append(tids[0])
        ids[name] = list(set(cand))
        print(f"  {name}: candidate first-token ids = {ids[name]}  (decode: {[tokenizer.decode([i]) for i in ids[name]]})")
    return ids


@torch.no_grad()
def score_batch(model, tokenizer, prompts, label_ids, device, max_len: int = 1024):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
    )
    input_ids = inputs["input_ids"].to(device)
    attn = inputs["attention_mask"].to(device)
    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    logits = out.logits  # (B, T, V)
    # 左 padding 下，真实最后一个 token 永远是 seq_len-1
    last_logits = logits[:, -1, :]  # (B, V)

    label_logits = torch.zeros(logits.size(0), len(LABEL_NAMES), device=device, dtype=last_logits.dtype)
    for li, name in enumerate(LABEL_NAMES):
        ids_list = label_ids[name]
        # 在多个候选 token 上取 logsumexp -> 等价合并
        sel = last_logits[:, ids_list]  # (B, n_candidates)
        label_logits[:, li] = torch.logsumexp(sel, dim=-1)
    return label_logits.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen7b")
    ap.add_argument("--splits", type=str, default="test")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="if >0 only first N samples (smoke test)")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--prompt_id", type=str, default="v2", choices=list(PROMPT_REGISTRY.keys()))
    args = ap.parse_args()
    system, few_shot = PROMPT_REGISTRY[args.prompt_id]
    print(f"[prompt_id={args.prompt_id}] system_chars={len(system)}  n_fewshot={len(few_shot)}")

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 关键：左 pad，确保 last logit 是 prompt 末尾

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded. dtype={dtype}.  Device map: {getattr(model, 'hf_device_map', 'single')}")

    print("Locating label token ids ...")
    label_ids = find_label_token_ids(tokenizer)

    device = next(model.parameters()).device

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for split in splits:
        items = load_split(split)
        if args.limit > 0:
            items = items[: args.limit]
        n = len(items)
        print(f"\n=== Split {split}: {n} items ===")

        all_logits = np.zeros((n, 3), dtype=np.float32)
        all_labels = np.array([LABEL_TO_ID[i["label"]] for i in items], dtype=np.int64)

        t0 = time.time()
        for i in tqdm(range(0, n, args.batch_size)):
            batch = items[i : i + args.batch_size]
            prompts = [build_prompt(tokenizer, b["text"], system, few_shot) for b in batch]
            logits = score_batch(model, tokenizer, prompts, label_ids, device, max_len=args.max_len)
            all_logits[i : i + len(batch)] = logits

        elapsed = time.time() - t0
        preds = all_logits.argmax(axis=-1)
        acc = accuracy_score(all_labels, preds)
        mf1 = f1_score(all_labels, preds, average="macro")
        print(f"\n[{split}] acc={acc:.4f}  mf1={mf1:.4f}  elapsed={elapsed:.1f}s ({n/elapsed:.1f} samples/s)")

        out = RESULTS_DIR / f"llm_teacher_{args.tag}_{split}.npz"
        np.savez(out, logits=all_logits, labels=all_labels)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
