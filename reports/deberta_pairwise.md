# Order-symmetric (pairwise) DeBERTa — December 3–4, 2026

A second DeBERTa-v3-xsmall experiment that replaces the first run's single
`[CLS] prompt [SEP] A [SEP] B [SEP]` input with a shared-encoder (siamese) design.
The first run and the pairwise runs are reported. All numbers are on the fixed 11,496-row validation
partition; the local test partition has not been scored.

## Results

| Model | Log loss | Log loss, temp-scaled† | Accuracy | Macro F1 | Tie F1 | Predicted A / B / tie |
|---|---:|---:|---:|---:|---:|---|
| DeBERTa, first run (256 tokens total, 2 epochs) | 1.0777 | 1.0765 | 39.34% | 0.308 | 0.417 | 72% / **0%** / 28% |
| **DeBERTa, pairwise, seed 42 (Mac, float32)** | **1.0049** | **0.9995** | **50.03%** | **0.496** | **0.424** | 36% / 37% / 27% |
| DeBERTa, pairwise, seed 43 (Kaggle T4, fp16) | 1.0010 | 0.9983 | 50.32% | 0.494 | 0.397 | 39% / 38% / 23% |
| DeBERTa, pairwise, text only (no hand-crafted features), seed 42 (Kaggle) | 1.0066 | 1.0023 | 49.58% | 0.490 | 0.412 | 37% / 37% / 26% |
| Stacked ensemble (`run_pairwise_comparison.py`) | 1.0009 | 1.0009 | 49.71% | 0.487 | 0.391 | — |
| numeric_hgb, swap-augmented | 1.0158 | 1.0153 | 48.48% | 0.475 | 0.385 | — |
| Class prior | 1.0972 | — | 34.91% | 0.173 | 0 | — |

† Temperature fitted on other prompt-grouped folds of validation (cross-fitted), the
same procedure used for the other calibrated numbers in the project.

95% prompt-grouped bootstrap CI for the seed-42 pairwise model's raw log loss: [0.9940, 1.0161].

- **Across seeds:** mean 1.0029 ± 0.0028 (seeds 42 and 43). The two runs pick the same answer on
  87.5% of rows. Seed 43 minus seed 42: −0.0039, 95% CI [−0.0072, −0.0001]. Averaging both seeds gives 0.9996
  and 50.34% accuracy.
- **Text only:** removing the 19 hand-crafted features changes log loss by +0.0017, 95% CI
  [−0.0051, +0.0072]. The difference is not significant: the skill comes from reading the text.
- The Kaggle runs used mixed precision and microbatches of 4 × 4 accumulation. Seed 42 used float32 and
  2 × 8. The effective batch (16 pairs) and every other setting are the same.
- An earlier exploratory continuation of the first run was dropped from the project. It
  scored 1.0790 and only reversed the position bias, from always A to almost always B.

## Was anything tuned on validation?

No hyperparameter was searched or selected on validation. Each configuration was trained once.

- **Settings fixed before the run:** 512 tokens per side, prompt capped at 96 tokens,
  encoder learning rate 3e-5, head 5e-4, layer-wise decay 0.9, cosine schedule with 6%
  warmup, 2 epochs, seed 42, effective batch of 16 pairs. They are standard
  DeBERTa fine-tuning choices and were not adjusted after seeing any score.
- **Validation was scored once**, after the fixed two-epoch budget. There was no
  early stopping and no checkpoint selection.
- **Pilots:** two short pilots (12–20 updates, at most 128 validation rows) checked
  that the script runs, how fast it is and how much memory it uses. The only change
  after the pilots was smaller microbatches with more gradient accumulation, because
  the first setting used about 14 GB of memory. The effective batch was unchanged.
- **Disclosure:** the *design* (shared encoder, order-equivariant head) was motivated by
  the first run's validation diagnostics, which showed it never predicted "B wins". This
  is a model-development decision informed by validation, as is normal for a development
  split. It is also the reason the local test partition is kept for the final one-shot
  score.
- Temperature scaling and blend weights are cross-fitted by prompt group (below).

## Method

```
side A = [CLS] prompt [SEP] answer A [SEP]      side B = [CLS] prompt [SEP] answer B [SEP]
          └──────── same DeBERTa encoder, mean pooled ────────┘
u_X = [pooled_X, MLP(standardised hand-crafted features of X + shared features)]
logit(A) = score(u_A, u_B)    logit(B) = score(u_B, u_A)    logit(tie) = tie(u_A+u_B, |u_A−u_B|, u_A·u_B)
```

- The prompt is encoded together with each answer, so attention relates answer tokens to
  the request. Each side gets up to 512 tokens. A short answer gives its unused room to
  the prompt, and truncated text keeps its head and tail.
- The head is exactly order-equivariant: swapping A and B swaps the two win
  probabilities. On all 11,496 validation rows the largest probability change after
  swapping was 0.0, and the top label agreed on 100% of rows.
- The 16 per-response features and 3 shared features from `src/features.py` are
  standardised with training statistics only. A and B share one set of statistics.
- Length-grouped batches, padded to multiples of 64, keep the Mac GPU fast.
  Training used float32 and took 8.3 hours on an M1 Pro.
- Truncated fields: prompt 4,785, A 7,565, B 7,614 (out of 45,983 train and validation rows).

## Cross-fitted blends

`scripts/crossfit_blend.py` uses 5 prompt-grouped folds of validation. For each fold,
the simplex weights (grid step 0.05) and the temperature are fitted on the other four
folds and scored on the held-out fold.

| Candidate | Cross-fitted log loss | Accuracy | Macro F1 | Δ vs pairwise DeBERTa [95% CI] | Weights (refit on all validation) |
|---|---:|---:|---:|---|---|
| Pairwise DeBERTa | 0.9995 | 50.03% | 0.496 | — | 1.0, T = 1.273 |
| Stacked ensemble | 1.0009 | 49.71% | 0.487 | +0.0015 [−0.0059, +0.0078] | 1.0, T = 0.976 |
| **DeBERTa + stacked** | **0.9883** | **50.59%** | **0.499** | **−0.0112 [−0.0166, −0.0071]** | 0.50 / 0.50, T = 0.974 |
| DeBERTa + stacked + LoRA (0.5B, 3 seeds) | 0.9883 | 50.66% | 0.500 | −0.0111 [−0.0167, −0.0071] | 0.50 / 0.50 / 0.00, T = 0.974 |

- The fold weights were stable: 0.50/0.50 in four folds and 0.55/0.45 in one.
- LoRA received 0 to 0.05 weight and does not improve the blend.
- On its own, the pairwise DeBERTa is statistically tied with the stacked ensemble.
  Blending the two is a clear improvement, because they make different errors: they
  agree on the top label for only 72% of rows.

**Validation-only candidate for the final model:** DeBERTa + stacked, at 0.5/0.5 with
temperature 0.974. It has the lowest cross-fitted log loss, and it is simpler than the
three-way blend, which ties it. The team decides, and then the local test is run once.

## Behaviour tests

Every trained model re-scored all 11,496 validation rows under one input change at a time
(`scripts/behaviour_tests.py`, `results/behaviour_tests/*.json`). The full write-up is in
[the behaviour keynote](deberta_behaviour_keynote.md).

| Test | Seed 42 | Seed 43 | Text only | Reading |
|---|---:|---:|---:|---|
| No prompt | −0.8 pts | −1.0 | −0.7 | Uses the question only a little |
| Wrong prompt | −1.0 | −1.2 | −1.3 | Same |
| Pad shorter answer | −2.7 | −3.0 | −3.2 | Filler halves the answer's win probability (0.26 → 0.13); length alone is not rewarded |
| Shuffle words | −10.7 | −15.3 | −14.6 | Reads word order and meaning; falls back to "tie" |
| Identical answers | tie 99.9% | 100% | 99.5% | Recognises equal answers; P(A) = P(B) exactly |
| Swap A and B | exact | exact | exact | No position bias |

## Reproduce

```bash
python -m unittest tests/test_pairwise_deberta.py -v
python scripts/train_pairwise_deberta.py --device mps --results results/deberta_pairwise   # ~8 h on M1 Pro
python scripts/crossfit_blend.py
python scripts/analyze_pairwise_deberta.py
python scripts/behaviour_tests.py --run results/deberta_pairwise --tag seed42 --rows 11496
```

The seed-43 and text-only runs, and the behaviour tests, were run on Kaggle T4 GPUs
(`kaggle/README.md`, `kaggle/pairwise_deberta_kaggle.ipynb`, `kaggle/behaviour/`). Each
training run took about 50 minutes there, against 8.3 hours on the Mac.

Outputs: `results/deberta_pairwise/metrics/validation.json`, `.../metrics/crossfit_blend.json`,
`.../predictions/deberta__siamese_len512__seed42__validation.npz`, plus `model.pt` and
the checkpoint, which are local only.

## Limitations

- Two seeds for the full model and one for text only.
- The model uses the prompt only weakly (removing it costs about 1 accuracy point). The
  96-token prompt cap and the small encoder are likely causes.
- Long prompts and answers are still truncated.
- The local test partition has not been scored. The DeBERTa model needs an inference
  pass over that partition before the one-shot test.
