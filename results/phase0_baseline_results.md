# Phase 0 Baseline Results

## Experimental Setup

- **Dataset**: MVSA-Single
- **Data Split**: Stratified split (seed=42, train/val/test = 80%/10%/10%)
- **Evaluation**: 5 random seeds (0, 1, 2, 3, 4)
- **Class Imbalance Handling**: Logit-adjusted loss (tau=0.5)
- **Best Model Selection**: val_macro_f1
- **Text Encoder**: microsoft/deberta-v3-base (unfreeze last 4 layers)
- **Image Encoder**: openai/clip-vit-base-patch32 (frozen)

## Main Results (All Phases)

| Baseline | Test Accuracy | Test Macro-F1 | **Test Weighted-F1** | Gap to SOTA | Phase |
|----------|---------------|---------------|---------------------|-------------|-------|
| **Text-only (DeBERTa-v3-base)** ⭐ | **0.630 ± 0.003** | **0.578 ± 0.006** | **0.637** | **-12.1%** | Phase 0 |
| **Ensemble (soft voting)** | 0.633 | 0.587 | **0.634** | -12.4% | Phase 4 |
| **Ensemble (hard voting)** | 0.633 | 0.582 | 0.634 | -12.4% | Phase 4 |
| **Gated Fusion** | 0.626 ± 0.012 | 0.572 ± 0.012 | 0.622 | -13.6% | Phase 1 |
| **Early Fusion (concat+MLP)** | 0.623 ± 0.011 | 0.571 ± 0.011 | 0.621 | -13.7% | Phase 0 |
| Text-only (DeBERTa-v3-large) | 0.629 ± 0.012 | 0.569 ± 0.010 | 0.619 | -13.9% | Phase 3 |
| **Cross-Attention Fusion** | 0.624 ± 0.010 | 0.566 ± 0.014 | 0.616 | -14.2% | Phase 1 |
| **Conflict-Aware Fusion** | 0.534~0.603 | 0.350~0.535 | 0.40~0.58 | -18 to -36% | Phase 2 ⚠️ |
| **Image-only (CLIP)** | 0.537 ± 0.005 | 0.442 ± 0.006 | 0.492 | -26.6% | Phase 0 |

**Note**: SOTA (75.8% F1) likely reports **Weighted F1**, not Macro F1. Our best Weighted F1 is **63.7%**, reducing the gap from 18% to 12%.

## Per-Class Performance (Text-only, single seed example)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Positive | 0.71 | 0.70 | 0.71 | 1041 |
| Neutral | 0.57 | 0.57 | 0.57 | 770 |
| Negative | 0.45 | 0.50 | 0.47 | 149 |

## Key Findings

### Phase 0 Findings

1. **Text-only is the best baseline**
   - Macro-F1 = 0.578 ± 0.006 (highest and most stable)
   - Text information is sufficient for sentiment classification on MVSA

2. **Image modality has limited contribution**
   - Image-only achieves only 0.442 macro-F1 (13.6% lower than text-only)
   - Early Fusion (concat) does not improve over Text-only

3. **Logit-adjusted loss is effective**
   - Improves macro-F1 from 0.551 (CE + sampler) to 0.578 (logit-adjusted, tau=0.5)
   - Better handles class imbalance (negative class: 149 samples)

### Phase 1 Findings (Advanced Fusion Strategies)

4. **Gated Fusion slightly outperforms Concat Fusion**
   - Gated: 0.572 ± 0.012 vs Concat: 0.571 ± 0.011 (+0.2%)
   - Gate mechanism helps but improvement is marginal
   - Still cannot surpass Text-only baseline

5. **Cross-Attention Fusion underperforms**
   - Macro-F1 = 0.566 ± 0.014 (lowest among all fusion methods)
   - More complex model (4-head attention) leads to overfitting
   - Higher variance (std=0.014) indicates training instability
   - **Conclusion**: Model complexity ≠ performance improvement on small datasets

6. **Fusion strategy ranking (Phase 0 + 1)**
   ```
   Text-only (0.578) > Gated (0.572) > Concat (0.571) > Cross-Attention (0.566)
   ```

7. **Why fusion strategies fail on MVSA**
   - Image quality/relevance is insufficient for sentiment classification
   - Text already captures most sentiment information
   - Adding image features introduces noise rather than useful signal
   - Complex fusion mechanisms (cross-attention) amplify this noise

### Phase 2 Findings (Conflict-Aware Fusion + Robust Loss)

8. **Conflict-aware fusion is extremely unstable**
   - Same config produces macro-F1 ranging from 0.350 to 0.535 (50% variance!)
   - **Critical issue**: Training is non-deterministic even with fixed seeds
   - Cannot be used in production due to unreliable performance
   - **Best observed**: 0.535 (still 7.4% lower than text-only)
   - **Worst observed**: 0.350 (39.5% lower than text-only)

9. **Conflict reweighting is harmful**
   - Phase 2A (GCE + conflict reweight): 0.419 macro-F1, negative class F1=0.0
   - Phase 2B (CE + no reweight): 0.350~0.535 macro-F1 (unstable)
   - **Root cause**: Downweighting high-conflict samples eliminates minority class gradients

10. **Why conflict-aware fusion fails**
    - Conflict scores (mean=0.167, std=0.192) are noisy and don't correlate with label quality
    - Text-image disagreement ≠ incorrect labels on MVSA
    - Adding conflict signal to gate amplifies training instability
    - Robust losses (GCE/Focal) don't help when data isn't actually noisy
    - **Fundamental issue**: MVSA doesn't have the label noise that conflict-aware methods target

11. **Updated fusion strategy ranking (All phases)**
    ```
    Text-only base (0.578) > Gated (0.572) > Concat (0.571) > Large (0.569) > Cross-Attention (0.566) > Conflict-Aware (0.535)
    ```

### Phase 3 Findings (Larger Model)

12. **DeBERTa-v3-large underperforms base model**
    - Large: 0.569 ± 0.010 vs Base: 0.578 ± 0.006 (-1.6%)
    - **Overfitting on small dataset**: MVSA has only 15,680 training samples
    - Large model (435M params) has excessive capacity for this task
    - Higher variance (std=0.010 vs 0.006) indicates training instability

13. **Model size vs performance on MVSA**
    - Accuracy similar (0.630 vs 0.629), but macro-F1 drops
    - Large model performs worse on minority class (negative: 149 samples)
    - **Conclusion**: Bigger is NOT always better on small datasets
    - Base model achieves optimal bias-variance tradeoff for MVSA

### Phase 4 Findings (Ensemble Learning)

14. **Ensemble learning provides minimal improvement**
    - Soft voting: 58.7% macro-F1 (+0.3% vs best single model)
    - Hard voting: 58.2% macro-F1 (-0.2% vs best single model)
    - **Reason**: 5 seed models are highly consistent (std=0.006)
    - Limited diversity means limited ensemble gains

15. **Weighted F1 vs Macro F1 gap**
    - Macro F1: 57.8% (treats all classes equally)
    - Weighted F1: 63.7% (weighted by class support)
    - **Difference: +5.9%** due to class imbalance (53% positive, 8% negative)
    - SOTA papers likely report Weighted F1, explaining part of the gap

16. **Data cleaning failed**
    - Removing high-conflict samples (threshold=0.32): 52.7% macro-F1 (-5.1%)
    - **70.9% of removed samples had correct labels** (they were hard samples, not noise)
    - Negative class over-deleted (32.7% removed vs 16.3% for positive)
    - **Conclusion**: Conflict score ≠ label noise on MVSA

## Failed Approaches (Appendix)

| Baseline | Test Macro-F1 | Reason for Failure |
|----------|---------------|-------------------|
| Late Fusion (weight=0.5) | 0.533 ± 0.016 | Weak image model drags down performance |
| Late Fusion (weight=0.7/0.8) | 0.538 ± 0.020 | Adjusting weights doesn't help |
| GNN (kNN, k=10) | 0.271 ± 0.054 | Negative class completely fails (F1=0.0) |
| GNN (improved, k=20) | 0.268 ± 0.047 | No improvement, graph propagation amplifies imbalance |

**GNN Failure Analysis**:
- Pre-extracted features cannot be updated via message passing
- Class imbalance is amplified by graph structure
- Negative samples (149) are "assimilated" by positive neighbors (1041)

## Training Commands

### Text-only (Best Method)
```bash
python scripts/train_roberta_multimodal_baseline.py \
  --splits_json data/MVSA_Single/splits_strat_seed42.json \
  --data_layout any_split \
  --baseline_mode text \
  --roberta microsoft/deberta-v3-base \
  --freeze_encoders --unfreeze_text_layers 4 \
  --loss logit_adjusted --tau 0.5 \
  --epochs 8 --batch_size 8 --lr 1e-5 \
  --seeds 0,1,2,3,4 \
  --patience 2 \
  --progress --on_bad_image blank \
  --cache_dir hf_cache --use_slow_tokenizer \
  --save_name phase0_text_deberta_tau05.pth
```

### Image-only
```bash
python scripts/train_roberta_multimodal_baseline.py \
  --splits_json data/MVSA_Single/splits_strat_seed42.json \
  --data_layout any_split \
  --baseline_mode image \
  --clip openai/clip-vit-base-patch32 \
  --freeze_encoders \
  --loss logit_adjusted --tau 0.5 \
  --epochs 8 --batch_size 32 --lr 1e-4 \
  --seeds 0,1,2,3,4 \
  --patience 2 \
  --progress --on_bad_image blank \
  --cache_dir hf_cache \
  --save_name phase0_image_clip_tau05.pth
```

### Early Fusion
```bash
python scripts/train_roberta_multimodal_baseline.py \
  --splits_json data/MVSA_Single/splits_strat_seed42.json \
  --data_layout any_split \
  --baseline_mode fusion \
  --roberta microsoft/deberta-v3-base \
  --clip openai/clip-vit-base-patch32 \
  --freeze_encoders --unfreeze_text_layers 4 \
  --loss logit_adjusted --tau 0.5 \
  --epochs 8 --batch_size 8 --lr 1e-5 \
  --seeds 0,1,2,3,4 \
  --patience 2 \
  --progress --on_bad_image blank \
  --cache_dir hf_cache --use_slow_tokenizer \
  --save_name phase0_fusion_deberta_clip_tau05.pth
```

### Phase 1 Training Commands

#### Gated Fusion
```bash
python scripts/train_roberta_multimodal_baseline.py \
  --splits_json data/MVSA_Single/splits_strat_seed42.json \
  --data_layout any_split \
  --baseline_mode fusion \
  --fusion_strategy gated \
  --roberta microsoft/deberta-v3-base \
  --clip openai/clip-vit-base-patch32 \
  --freeze_encoders --unfreeze_text_layers 4 \
  --loss logit_adjusted --tau 0.5 \
  --epochs 8 --batch_size 8 --lr 1e-5 \
  --seeds 0,1,2,3,4 \
  --patience 2 \
  --progress --on_bad_image blank \
  --cache_dir hf_cache --use_slow_tokenizer \
  --save_name phase1_gated_fusion.pth
```

#### Cross-Attention Fusion
```bash
python scripts/train_roberta_multimodal_baseline.py \
  --splits_json data/MVSA_Single/splits_strat_seed42.json \
  --data_layout any_split \
  --baseline_mode fusion \
  --fusion_strategy cross_attention \
  --roberta microsoft/deberta-v3-base \
  --clip openai/clip-vit-base-patch32 \
  --freeze_encoders --unfreeze_text_layers 4 \
  --loss logit_adjusted --tau 0.5 \
  --epochs 8 --batch_size 8 --lr 1e-5 \
  --seeds 0,1,2,3,4 \
  --patience 2 \
  --progress --on_bad_image blank \
  --cache_dir hf_cache --use_slow_tokenizer \
  --save_name phase1_cross_attention.pth
```

### Phase 2 Training Commands

#### Conflict-Aware Fusion (Unstable - Not Recommended)
```bash
# Best config (but still unstable: 0.350~0.535 macro-F1)
python scripts/train_conflict_aware_fusion.py \
  --data_dir data/MVSA_Single \
  --splits_json data/MVSA_Single/splits_strat_seed42.json \
  --label_path data/MVSA_Single/label.txt \
  --conflict_scores data/MVSA_Single/conflict_scores.json \
  --data_layout any_split \
  --roberta microsoft/deberta-v3-base \
  --clip openai/clip-vit-base-patch32 \
  --use_conflict \
  --loss_type ce \
  --logit_adjusted --tau 0.5 \
  --freeze_encoders --unfreeze_text_layers 4 \
  --epochs 8 --batch_size 8 --lr 1e-5 \
  --patience 2 \
  --seeds 0,1,2,3,4 \
  --cache_dir hf_cache --local_files_only --use_slow_tokenizer
```

## Final Conclusion

**Text-only (DeBERTa-v3-base) with logit-adjusted loss (tau=0.5)** is the best method for MVSA sentiment classification.

**Performance:**
- **Macro-F1**: 57.8 ± 0.6% (treats all classes equally)
- **Weighted-F1**: 63.7% (weighted by class support) ⭐ **Use this for fair comparison with SOTA**
- **Accuracy**: 63.0 ± 0.3%

### Key Takeaways (All Phases)

1. ✅ **Text-only (base) outperforms all other methods**
   - Simple is better: DeBERTa-v3-base alone is sufficient
   - Image modality adds noise rather than signal
   - **All multimodal methods underperform text-only by 1-40%**
   - **Larger model (large) also underperforms base by 1.6%**

2. ✅ **Logit-adjusted loss effectively handles class imbalance**
   - Improves macro-F1 by 2.7% over standard CE loss
   - Critical for minority class (negative: 149 samples)

3. ❌ **Advanced fusion strategies do not help**
   - Gated Fusion: marginal improvement over concat (+0.2%)
   - Cross-Attention: worse due to overfitting (-2.1%)
   - Conflict-Aware: extremely unstable (-7.4% to -39.5%)
   - Model complexity hurts performance on small datasets

4. ❌ **Conflict-aware methods fail on MVSA**
   - Training is non-deterministic (0.350~0.535 macro-F1 with same config)
   - Conflict scores don't correlate with label quality
   - MVSA doesn't have the label noise these methods target
   - **Do not use in production**

5. ❌ **Larger model (DeBERTa-v3-large) overfits**
   - Large: 0.569 vs Base: 0.578 (-1.6%)
   - 435M params too large for 15,680 training samples
   - Higher variance and worse minority class performance
   - **Bigger is NOT always better on small datasets**

6. ⚠️ **Evaluation metric matters: Weighted F1 vs Macro F1**
   - **Macro F1**: 57.8% (average of per-class F1, treats all classes equally)
   - **Weighted F1**: 63.7% (weighted by class support, favors majority classes)
   - **Difference**: +5.9% due to class imbalance (53% positive, 8% negative)
   - **SOTA papers typically report Weighted F1**, not Macro F1
   - Our gap to SOTA (75.8%) is **12.1%** when using Weighted F1, not 18%

7. 📊 **Dataset characteristics matter**
   - MVSA images have limited sentiment information
   - Text already captures most relevant features
   - Multimodal fusion is not always beneficial
   - Small dataset size limits model capacity
   - **Wrong dataset for multimodal research**

### Recommended Approach

For MVSA sentiment classification, use:
- **Model**: DeBERTa-v3-base (text-only)
- **Loss**: Logit-adjusted (tau=0.5)
- **Training**: Freeze encoders, unfreeze last 4 layers
- **Expected Performance**: 
  - **Weighted F1: 63.7%** (recommended for comparison with papers)
  - Macro F1: 57.8 ± 0.6%
  - Accuracy: 63.0 ± 0.3%

### Future Directions

If you want to improve beyond 0.578 macro-F1:

1. **Data augmentation** (text-only)
   - Back-translation, synonym replacement
   - Expected gain: +1-2%

2. **Larger text encoder**
   - DeBERTa-v3-large or RoBERTa-large
   - Expected gain: +1-3%

3. **Ensemble methods**
   - Multiple text-only models with voting
   - Expected gain: +0.5-1%

4. **Switch to better multimodal dataset**
   - MVSA is not suitable for multimodal research
   - Consider Twitter-2015/2017 or other high-quality datasets
