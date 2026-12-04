# DeBERTa: from the first model to the latest model — December 3–4, 2026

The DeBERTa part of the project has two models:

1. **First model:** DeBERTa-v3-xsmall fine-tuned on one `[CLS] prompt [SEP] A [SEP] B [SEP]` input of 256 tokens.
2. **Latest model:** the same pretrained DeBERTa-v3-xsmall, fine-tuned again with an order-symmetric
   (shared-encoder) design that the first model's tests showed was needed.

Numbers are on the fixed 11,496-row validation partition unless marked otherwise. The final model was scored once on the 11,494-row local test partition (section "Held-out local test").

## Results

| Model | Log loss | Log loss, temp-scaled† | Accuracy | Macro F1 | Tie F1 | Predicted A / B / tie |
|---|---:|---:|---:|---:|---:|---|
| First DeBERTa (256 tokens total, 2 epochs) | 1.0777 | 1.0765 | 39.34% | 0.308 | 0.417 | 72% / **0%** / 28% |
| **Latest DeBERTa (order-symmetric, 512 tokens per side, 2 epochs)** | **1.0010** | **0.9983** | **50.32%** | **0.494** | **0.397** | 39% / 38% / 23% |
| Stacked feature ensemble (team) | 1.0009 | 1.0009 | 49.71% | 0.487 | 0.391 | — |
| Numerical boosting, swap-augmented (team) | 1.0158 | 1.0153 | 48.48% | 0.475 | 0.385 | — |
| Class prior | 1.0972 | — | 34.91% | 0.173 | 0 | — |

† Temperature fitted on other prompt-grouped folds of validation (cross-fitted), the same
procedure used for the other calibrated numbers in the project.

- **Improvement over the first model:** log loss −0.0766, 95% prompt-grouped bootstrap CI
  [−0.0864, −0.0675]; accuracy +11.0 points. The first model never predicted "B wins"; the latest
  model predicts A and B equally often.
- 95% bootstrap CI for the latest model's raw log loss: [0.9918, 1.0105].
- The latest model was fine-tuned on a Kaggle T4 GPU (mixed precision, microbatch 4 × 4
  accumulation, seed 43) in 55 minutes.

## How the tests on the first model led to the latest model

| Test on the first model | Finding | Change made in the latest model |
|---|---|---|
| Prediction counts | Predicted "A wins" for 72% of rows and "B wins" for none | One shared encoder reads A and B the same way |
| Swap A and B (`scripts/check_deberta_swap.py`) | Favoured whichever answer came first; 73% of top predictions changed after the swap | Order-equivariant head: swapping A and B swaps the output exactly |
| Input length | The prompt and both answers shared one 256-token budget | 512 tokens per side; long text keeps its head and tail |
| Log loss | 1.0777, only 0.02 better than the class prior | Layer-wise learning rates, hand-crafted comparison features, cross-fitted temperature |

The model was **fine-tuned, not trained from scratch**: both models start from the same pretrained
DeBERTa-v3-xsmall weights (pinned revision `4b41981`).

## Was anything tuned on validation?

No hyperparameter was searched or selected on validation.

- **Settings fixed before the run:** 512 tokens per side, prompt capped at 96 tokens,
  encoder learning rate 3e-5, head 5e-4, layer-wise decay 0.9, cosine schedule with 6%
  warmup, 2 epochs, effective batch of 16 pairs. They are standard DeBERTa fine-tuning
  choices and were not adjusted after seeing any score.
- **Validation was scored once per run**, after the fixed two-epoch budget. There was no
  early stopping and no checkpoint selection.
- **Pilots:** short pilots (8–20 updates, at most 128 validation rows) checked that the script
  runs, how fast it is and how much memory it uses.
- **Disclosure:** the *design* was motivated by the first model's validation tests (above). This
  is a model-development decision informed by validation, as is normal for a development split,
  and it is the reason the local test partition is kept for the final one-shot score. The same
  configuration was also run on the Mac with seed 42 (a repeat run, below); the Kaggle run is the
  one kept as the latest model. Its advantage over the repeat run is small (−0.0039 log loss,
  95% CI [−0.0075, −0.0003]).
- Temperature scaling and blend weights are cross-fitted by prompt group (below).

## Method (latest model)

```
side A = [CLS] prompt [SEP] answer A [SEP]      side B = [CLS] prompt [SEP] answer B [SEP]
          └──────── same DeBERTa encoder, mean pooled ────────┘
u_X = [pooled_X, MLP(standardised hand-crafted features of X + shared features)]
logit(A) = score(u_A, u_B)    logit(B) = score(u_B, u_A)    logit(tie) = tie(u_A+u_B, |u_A−u_B|, u_A·u_B)
```

- The prompt is encoded together with each answer, so attention relates answer tokens to
  the request. Each side gets up to 512 tokens. A short answer gives its unused room to
  the prompt, and truncated text keeps its head and tail.
- The head is exactly order-equivariant: on all 11,496 validation rows the largest probability
  change after swapping A and B was 3e-8, and the top label agreed on 100% of rows.
- The 16 per-response features and 3 shared features from `src/features.py` are
  standardised with training statistics only. A and B share one set of statistics.
- Length-grouped batches, padded to multiples of 64, keep the GPU fast.
- Truncated fields: prompt 4,785, A 7,565, B 7,614 (out of 45,983 train and validation rows).

## Tests on the latest model

### 1. Checks that the result is real

| Check | Result | Files |
|---|---|---|
| **Repeat run** (same settings, seed 42, Mac, float32) | 1.0049 log loss, 0.9995 temp-scaled, 50.03% accuracy. Same answer as the latest model on 87.5% of rows | `results/deberta_checks/repeat_run_seed42/` |
| **Text-only ablation** (hand-crafted features removed, seed 42, Kaggle) | 1.0066 log loss, 1.0023 temp-scaled, 49.58% accuracy. Against the repeat run with features: +0.0017, 95% CI [−0.0051, +0.0072], not significant — the skill comes from reading the text | `results/deberta_checks/text_only_seed42/` |

### 2. Behaviour tests (one input change at a time)

Each frozen model re-scored all 11,496 validation rows under one input change
(`scripts/behaviour_tests.py`, `results/behaviour_tests/*.json`). The tests were run on the latest
model and repeated on the two check runs. The full write-up is in
[the behaviour keynote](deberta_behaviour_keynote.md).

| Test | Latest model | Repeat run | Text only | Reading |
|---|---:|---:|---:|---|
| No prompt | −1.0 pts | −0.8 | −0.7 | Uses the question only a little |
| Wrong prompt | −1.2 | −1.0 | −1.3 | Same |
| Pad shorter answer | −3.0 | −2.7 | −3.2 | Filler halves the answer's win probability (0.27 → 0.14); length alone is not rewarded |
| Shuffle words | −15.3 | −10.7 | −14.6 | Reads word order and meaning; falls back to "tie" |
| Identical answers | tie 100% | 99.9% | 99.5% | Recognises equal answers; P(A) = P(B) exactly |
| Swap A and B | exact | exact | exact | No position bias |

### 3. Slice analysis (`scripts/analyze_pairwise_deberta.py`)

- Picks the longer answer 70% of the time when it picks a winner; humans do 61%.
- Weakest on code (45.2%), answers of similar length (46.4%), multi-turn conversations (47.3%)
  and long prompts (49.1%).
- When it is more than 70% confident, it is right 76% of the time.

## Final model: fixed 0.5/0.5 blend

The final model averages the latest DeBERTa and the stacked feature ensemble with **equal
weights, fixed in advance as a prior**. The weights were not tuned on validation, so the
validation number is not self-selected. Only a temperature is fitted.

`scripts/crossfit_blend.py` uses 5 prompt-grouped folds of validation. For each fold, the
temperature (and, for the comparison rows, the simplex weights on a 0.05 grid) is fitted on
the other four folds and scored on the held-out fold.

| Candidate | Cross-fitted log loss | Accuracy | Macro F1 | Δ vs latest DeBERTa [95% CI] | Weights (refit on all validation) |
|---|---:|---:|---:|---|---|
| Latest DeBERTa | 0.9983 | 50.32% | 0.494 | — | 1.0, T = 1.190 |
| Stacked ensemble | 1.0009 | 49.71% | 0.487 | +0.0027 [−0.0036, +0.0086] | 1.0, T = 0.976 |
| **Final: latest DeBERTa + stacked, fixed 0.5 / 0.5** | **0.9878** | **51.12%** | **0.502** | **−0.0105 [−0.0152, −0.0066]** | 0.50 / 0.50 (fixed), T = 0.945 |
| *Comparison:* weights tuned on validation | 0.9879 | 51.20% | 0.503 | −0.0104 [−0.0150, −0.0067] | 0.55 / 0.45, T = 0.957 |
| *Comparison:* tuned, + LoRA (0.5B, 3 seeds) | 0.9879 | 51.20% | 0.503 | −0.0104 [−0.0150, −0.0067] | 0.55 / 0.45 / 0.00, T = 0.957 |

- Tuning the weights gains nothing over the fixed 0.5/0.5 prior (0.9879 against 0.9878).
- LoRA received 0 weight and does not improve the blend.
- On its own, the latest DeBERTa is statistically tied with the stacked ensemble. Blending the two
  is a clear improvement, because they make different errors: they agree on the top label for
  only 73% of rows.

**Final model:** latest DeBERTa + stacked at fixed 0.5/0.5, temperature
0.945 fitted on validation. It is scored once on the local test with
`scripts/run_local_test.py --npz <deberta_test.npz> <stacked_test.npz> --weights 0.5 0.5 --temperature 0.9452 --name final_blend`.

## Held-out local test (scored once)

| Final model | Rows | Log loss [95% CI] | Accuracy | Macro F1 | Tie F1 |
|---|---:|---:|---:|---:|---:|
| **Latest DeBERTa + stacked, fixed 0.5/0.5, T = 0.9452** | 11,494 | **0.9958** [0.9867, 1.0045] | **50.14%** | **0.493** | 0.403 |
| Same, without the 49 cross-split duplicate pairs | 11,445 | 0.9975 | 50.05% | 0.491 | — |
| Class prior | 11,494 | 1.0972 | 34.91% | 0.173 | 0 |

- Validation (cross-fitted) was 0.9878 and 51.12%, so the test is 0.008 log loss worse and one accuracy point lower: a small, expected gap.
- Test probabilities came from the saved models without refitting. `scripts/predict_test_deberta.py` and `scripts/predict_test_stacked.py` first reproduce their saved validation predictions. DeBERTa's test predictions were made on a Kaggle T4 (`kaggle/test_predictions/`) and on the Mac; the two agree to within 1e-6, and the Kaggle file, which finished first, was used.
- Output: `results/metrics/local_test_final_blend.json`.

## Reproduce

```bash
python -m unittest tests/test_pairwise_deberta.py -v
python scripts/train_pairwise_deberta.py --device cuda --fp16 --batch-size 4 --accumulation 4 --seed 43 --results results/deberta_pairwise   # ~55 min on a T4
python scripts/crossfit_blend.py
python scripts/analyze_pairwise_deberta.py
python scripts/behaviour_tests.py --run results/deberta_pairwise --tag deberta_pairwise --rows 11496 --device cuda
python scripts/predict_test_deberta.py --device mps        # test probabilities only, no score
python scripts/predict_test_stacked.py                     # test probabilities only, no score
python scripts/run_local_test.py --npz results/deberta_pairwise/predictions/deberta__siamese_len512__seed43__test.npz \
    results/pairwise_comparison/predictions/pairwise__stacked__seed42__test.npz --weights 0.5 0.5 --temperature 0.9452 --name final_blend   # ONCE
```

The Kaggle notebooks are in `kaggle/` (see `kaggle/README.md`). On an M1 Pro the same training takes
about 8.3 hours (`--device mps`, batch 2, accumulation 8).

Outputs: `results/deberta_pairwise/metrics/{validation, crossfit_blend, behaviour_analysis}.json`,
`results/behaviour_tests/deberta_pairwise.json`, plus `model.pt` and the predictions, which are local only.

## Limitations

- The model uses the prompt only weakly (removing it costs about 1 accuracy point). The
  96-token prompt cap and the small encoder are likely causes.
- Long prompts and answers are still truncated.
- The local test was scored once, for the final blend only. DeBERTa alone was not scored on test.
