"""
Quick evaluation script: load saved model checkpoints and evaluate on test set.
Usage:
  python scripts/eval_saved_models.py --model_pattern models/phase6_multi_granularity_seed*.pth --fusion_strategy multi_granularity
"""
import os, sys, json, glob, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.train_roberta_multimodal_baseline import (
    MVSASingleDataset,
    RobertaClipConcatClassifier,
    RobertaClipGatedFusionClassifier,
    RobertaClipCrossAttentionClassifier,
    RobertaClipMultiGranularityClassifier,
    build_collate_fn,
    read_label_map,
    evaluate,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_pattern", type=str, required=True, help="Glob pattern for model files, e.g. models/phase6_*_seed*.pth")
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single"))
    parser.add_argument("--splits_json", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "splits_strat_seed42.json"))
    parser.add_argument("--label_path", type=str, default=os.path.join(PROJECT_ROOT, "data", "MVSA_Single", "label.txt"))
    parser.add_argument("--data_layout", type=str, default="any_split")
    parser.add_argument("--baseline_mode", type=str, default="fusion")
    parser.add_argument("--fusion_strategy", type=str, default="concat",
                        choices=["concat", "gated", "cross_attention", "multi_granularity"])
    parser.add_argument("--roberta", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--clip", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--mlp_hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--cache_dir", type=str, default="hf_cache")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    parser.add_argument("--on_bad_image", type=str, default="blank")
    args = parser.parse_args()

    model_files = sorted(glob.glob(args.model_pattern))
    if not model_files:
        print(f"No model files found matching: {args.model_pattern}")
        return
    print(f"Found {len(model_files)} model files:")
    for f in model_files:
        print(f"  {f}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = args.cache_dir if args.cache_dir else None

    # --- build test loader (once) ---
    id2label = read_label_map(args.label_path)
    test_ds = MVSASingleDataset(
        os.path.abspath(args.data_dir), "test",
        os.path.abspath(args.splits_json), id2label,
        baseline_mode=args.baseline_mode,
        data_layout=args.data_layout, skip_missing=True,
    )
    print(f"Test samples: {len(test_ds)}")

    if args.use_slow_tokenizer:
        from transformers import DebertaV2Tokenizer
        tokenizer = DebertaV2Tokenizer.from_pretrained(args.roberta, cache_dir=cache_dir, local_files_only=args.local_files_only)
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.roberta, use_fast=True, cache_dir=cache_dir, local_files_only=args.local_files_only)

    from transformers import CLIPProcessor
    clip_processor = CLIPProcessor.from_pretrained(args.clip, cache_dir=cache_dir, local_files_only=args.local_files_only)

    collate_fn = build_collate_fn(tokenizer, clip_processor, args.max_length, on_bad_image=args.on_bad_image, baseline_mode=args.baseline_mode)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # --- select model class ---
    strategy_map = {
        "concat": RobertaClipConcatClassifier,
        "gated": RobertaClipGatedFusionClassifier,
        "cross_attention": RobertaClipCrossAttentionClassifier,
        "multi_granularity": RobertaClipMultiGranularityClassifier,
    }
    ModelClass = strategy_map[args.fusion_strategy]

    # --- evaluate each model ---
    results = []
    for mf in model_files:
        print(f"\n{'='*60}")
        print(f"Evaluating: {mf}")
        model = ModelClass(
            roberta_name=args.roberta, clip_name=args.clip,
            num_classes=3, mlp_hidden=args.mlp_hidden, dropout=args.dropout,
            baseline_mode=args.baseline_mode,
            cache_dir=cache_dir, local_files_only=args.local_files_only,
        )
        ckpt = torch.load(mf, map_location=device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        model.to(device)

        metrics = evaluate(model, test_loader, device, show_progress=False, desc=os.path.basename(mf))
        print(f"  Acc:      {metrics['acc']:.4f}")
        print(f"  Macro-F1: {metrics['macro_f1']:.4f}")
        print(f"  Report:\n{metrics['report']}")
        results.append({"file": mf, "acc": metrics["acc"], "macro_f1": metrics["macro_f1"]})

        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    # --- summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    accs = np.array([r["acc"] for r in results])
    f1s = np.array([r["macro_f1"] for r in results])
    for r in results:
        print(f"  {os.path.basename(r['file'])}: acc={r['acc']:.4f}  macro_f1={r['macro_f1']:.4f}")
    print(f"\nMean acc:      {accs.mean():.4f} ± {accs.std(ddof=1):.4f}")
    print(f"Mean macro_f1: {f1s.mean():.4f} ± {f1s.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
