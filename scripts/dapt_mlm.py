"""Domain-Adaptive Pretraining via MLM on a tweet corpus.

Continues masked-LM pretraining of a base encoder (e.g. DeBERTa-v3-large) on
tweet-domain unlabeled text, then saves the resulting backbone for downstream
fine-tuning on SemEval.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)


class TextLineDataset(TorchDataset):
    """Pre-tokenize all lines once; return list-of-int input_ids per index.

    DataCollatorForLanguageModeling will handle padding + masking.
    """

    def __init__(self, tokenizer, lines, max_length: int):
        self.examples = []
        # Tokenize in chunks to avoid huge intermediate lists in memory.
        for i in range(0, len(lines), 1000):
            chunk = lines[i : i + 1000]
            enc = tokenizer(
                chunk,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_special_tokens_mask=True,
            )
            for j in range(len(chunk)):
                self.examples.append({
                    "input_ids": enc["input_ids"][j],
                    "attention_mask": enc["attention_mask"][j],
                    "special_tokens_mask": enc["special_tokens_mask"][j],
                })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="microsoft/deberta-v3-large")
    ap.add_argument("--corpus", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "dapt_corpus_100k.txt"))
    ap.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "models" / "deberta_v3_large_dapt"))
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--mlm_prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help=">0 restricts lines for smoke tests")
    ap.add_argument("--save_steps", type=int, default=2000)
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--cache_dir", type=str, default=str(PROJECT_ROOT / "hf_cache"))
    args = ap.parse_args()

    set_seed(args.seed)

    # --- Load tokenizer & model ---
    tok = AutoTokenizer.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        use_fast=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    # DeBERTa-v3 saves its MLM head under `lm_predictions.lm_head.*` but
    # `DebertaV2ForMaskedLM` looks for `cls.predictions.*`.  We re-map those
    # weights from the raw state dict so the head is not randomly init-ed.
    if "deberta" in args.model.lower() and "v3" in args.model.lower():
        try:
            from transformers.utils import cached_file
            import safetensors.torch as st_torch

            w_file = cached_file(
                args.model,
                "pytorch_model.bin",
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
                _raise_exceptions_for_missing_entries=False,
            )
            raw_sd = None
            if w_file and os.path.exists(w_file):
                raw_sd = torch.load(w_file, map_location="cpu", weights_only=False)
            else:
                sf_file = cached_file(
                    args.model,
                    "model.safetensors",
                    cache_dir=args.cache_dir,
                    local_files_only=args.local_files_only,
                    _raise_exceptions_for_missing_entries=False,
                )
                if sf_file and os.path.exists(sf_file):
                    raw_sd = st_torch.load_file(sf_file)

            if raw_sd is None:
                print("[WARN] could not locate raw weights for MLM head re-mapping")
            else:
                rename = {
                    "lm_predictions.lm_head.LayerNorm.weight": "cls.predictions.transform.LayerNorm.weight",
                    "lm_predictions.lm_head.LayerNorm.bias":   "cls.predictions.transform.LayerNorm.bias",
                    "lm_predictions.lm_head.dense.weight":     "cls.predictions.transform.dense.weight",
                    "lm_predictions.lm_head.dense.bias":       "cls.predictions.transform.dense.bias",
                    "lm_predictions.lm_head.bias":             "cls.predictions.bias",
                }
                patch = {}
                for src, dst in rename.items():
                    if src in raw_sd:
                        patch[dst] = raw_sd[src]
                # decoder.bias is tied to predictions.bias
                if "cls.predictions.bias" in patch:
                    patch["cls.predictions.decoder.bias"] = patch["cls.predictions.bias"].clone()
                missing_before = set(rename.values()) - set(patch.keys())
                msd = model.state_dict()
                loaded = 0
                for k, v in patch.items():
                    if k in msd and msd[k].shape == v.shape:
                        msd[k] = v
                        loaded += 1
                model.load_state_dict(msd, strict=False)
                print(f"[DAPT] re-mapped {loaded}/{len(rename)+1} MLM head tensors"
                      f" (missing: {sorted(missing_before)})")
        except Exception as e:
            print(f"[WARN] DeBERTa MLM head re-map failed: {e}")
    # DeBERTa-v3 weights default to fp16 which can overflow; force fp32.
    model = model.to(dtype=torch.float32)

    # --- Load corpus ---
    lines: list[str] = []
    with open(args.corpus, encoding="utf-8") as f:
        for i, ln in enumerate(f):
            s = ln.strip()
            if not s:
                continue
            lines.append(s)
            if args.limit and len(lines) >= args.limit:
                break
    print(f"Loaded {len(lines)} lines from {args.corpus}")

    print("Tokenizing corpus ...")
    ds_tok = TextLineDataset(tok, lines, args.max_length)
    print(f"Tokenized {len(ds_tok)} examples")

    collator = DataCollatorForLanguageModeling(
        tokenizer=tok,
        mlm=True,
        mlm_probability=args.mlm_prob,
        pad_to_multiple_of=8,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use bf16 if asked (safer than fp16 for DeBERTa), else fp16 if asked.
    train_args = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="linear",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to=[],
        fp16=args.fp16,
        bf16=args.bf16,
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds_tok,
        data_collator=collator,
    )

    # Eval on a tiny held-out slice for perplexity sanity check
    n_eval = min(500, len(ds_tok))
    eval_slice = torch.utils.data.Subset(ds_tok, list(range(n_eval)))
    # quick pre-train perplexity
    pre = trainer.evaluate(eval_slice)
    pre_ppl = math.exp(pre["eval_loss"]) if "eval_loss" in pre else float("nan")
    print(f"Pre-DAPT eval_loss={pre.get('eval_loss', float('nan')):.4f} ppl={pre_ppl:.2f}")

    trainer.train()

    post = trainer.evaluate(eval_slice)
    post_ppl = math.exp(post["eval_loss"]) if "eval_loss" in post else float("nan")
    print(f"Post-DAPT eval_loss={post.get('eval_loss', float('nan')):.4f} ppl={post_ppl:.2f}")

    # Save final model + tokenizer at out_dir for direct use as HF path
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print(f"Saved DAPT model -> {out_dir}")


if __name__ == "__main__":
    main()
