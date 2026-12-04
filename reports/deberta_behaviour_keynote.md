# DeBERTa: how we tested it and how it behaves (presentation keynote)

All numbers are on the team's fixed **validation partition (11,496 rows)**, except the final
held-out test result in section 1. Accuracy has a 33.3% chance level with three classes; the class
prior scores 34.9%. Lower log loss is better.

---

## 1. What we trained

Two DeBERTa models, both fine-tuned from the same pretrained DeBERTa-v3-xsmall:

| Model | Where | Log loss | Calibrated | Accuracy | Macro F1 |
|---|---|---:|---:|---:|---:|
| First DeBERTa (one input, 256 tokens) | Mac | 1.0777 | 1.0765 | 39.3% | 0.308 |
| **Latest DeBERTa (order-symmetric)** | Kaggle T4, fp16, 55 min | **1.0010** | **0.9983** | **50.3%** | **0.494** |
| Stacked feature ensemble (team) | — | 1.0009 | 1.0009 | 49.7% | 0.487 |
| **Final: latest DeBERTa + stacked, fixed 0.5/0.5 (cross-fitted temperature)** | — | — | **0.9878** | **51.1%** | 0.502 |

- **Held-out local test (scored once):** the final blend scored **0.9958 log loss, 50.14% accuracy** on
  11,494 unseen rows (validation 0.9878, 51.1%). Removing the 49 cross-split duplicates gives 0.9975.
- **First → latest:** log loss −0.077 (95% CI [−0.086, −0.068]), accuracy +11 points.
- **The first model's tests drove the redesign:** it predicted "A wins" 72% of the time and never
  "B wins", and swapping A and B changed 73% of its top predictions.
- **Checks on the latest model:**
  - a repeat run with the same settings (seed 42, Mac) scores 1.0049 and agrees on 87.5% of rows;
  - a text-only run without the hand-crafted features scores 1.0066, not significantly different.
- **No position bias:** swapping A and B swaps the output exactly.

The latest model used mixed precision and microbatches of 4 × 4 accumulation on Kaggle. The repeat
run used float32 and 2 × 8 on the Mac. The effective batch of 16 pairs and all other settings are the same.

---

## 2. What we tested: seven questions

| # | Question about the model | Test (one change at a time) |
|---|---|---|
| Q1 | Does it use the **question** (prompt)? | **No prompt:** remove the prompt. **Wrong prompt:** give each pair another row's prompt. |
| Q2 | Does it reward **length itself**? | **Pad shorter:** append neutral filler until the shorter answer becomes the longer one. |
| Q3 | Does it read **meaning or just words**? | **Shuffle words:** scramble the word order inside each answer. Same words, no meaning. |
| Q4 | Does it understand **"equally good"**? | **Identical:** replace answer B with a copy of answer A. |
| Q5 | Is its choice affected by **position**? | **Swap:** exchange A and B. |
| Q6 | Is the skill from **text or from features**? | **Ablation:** retrain without the hand-crafted features. |
| Q7 | Is the result **luck**? | **Repeat run:** same settings, different random start. |

---

## 3. How we tested it (method)

1. **Data:** validation partition only (11,496 rows, prompt-grouped, never trained on). The local
   test partition stays untouched for the one-shot final score.
2. **Frozen models:** Q1–Q5 do **not** retrain anything. Each trained model re-scores the same
   rows with a changed input. Q6 and Q7 are new training runs with everything else fixed.
3. **One change at a time:** each test changes exactly one thing and compares with the
   unchanged input ("original") on the **same rows**. This is a controlled experiment, so the
   difference is caused by that change.
4. **What we measured for each test:**
   - change in accuracy and log loss;
   - share of rows whose predicted winner changed;
   - test-specific measures, such as the padded answer's win probability before and after, or
     the tie probability for identical answers.
5. **Uncertainty:** a bootstrap 95% interval on every accuracy change (1,000 resamples). Model
   comparisons use a paired bootstrap over prompt groups.
6. **Repeated on the check runs:** the latest model, the repeat run and the text-only run, to check
   whether the behaviour is a property of the method or of one lucky run.
7. **Tools:** `scripts/behaviour_tests.py` (tests), `scripts/analyze_pairwise_deberta.py` (slices),
   `scripts/crossfit_blend.py` (blend). It ran on Kaggle T4 GPUs; outputs are in
   `results/behaviour_tests/*.json`.

---

## 4. How the model behaved

Accuracy change versus the original input, with the 95% interval:

| Test | Latest model | Repeat run | Text only | Other measure (latest / repeat / text) |
|---|---:|---:|---:|---|
| Original | 50.3% | 50.0% | 49.6% | — |
| No prompt | −1.0 pts [−1.5, −0.4] | −0.8 [−1.4, −0.2] | −0.7 [−1.3, −0.2] | Predicted winner changed on 14% / 15% / 14% of rows |
| Wrong prompt | −1.2 [−1.8, −0.5] | −1.0 [−1.6, −0.3] | −1.3 [−1.9, −0.6] | Predicted winner changed on 16% / 15% / 16% of rows |
| Pad shorter answer | −3.0 [−3.8, −2.1] | −2.7 [−3.6, −1.7] | −3.2 [−4.2, −2.3] | Padded answer's win probability **0.27 → 0.14 / 0.26 → 0.13 / 0.27 → 0.12**; it became the predicted winner on ≤0.1% of rows |
| Shuffle words | **−15.3** [−16.5, −14.0] | **−10.7** [−11.8, −9.5] | **−14.6** [−15.8, −13.4] | Predicts "tie" on 83% / 70% / 82% of rows |
| Identical answers | (see note) | | | Predicts tie on **100% / 99.9% / 99.5%** of rows; P(A) = P(B) exactly |
| Swap A and B | 0 | 0 | 0 | Probabilities swap exactly (difference ≤ 3e-8) |

Note: in the identical-answers test the original labels no longer apply, so its accuracy is not
meaningful. What matters is whether the model says "tie".

---

## 5. What we found, and why

**F1. It reads meaning, not just words.** *(Shuffle test)*
Scrambling word order drops accuracy by 11–15 points, to about 35–39%, close to the 35% class
prior, and the model falls back to "tie". The words are identical, so a bag-of-words model would
not notice. The model relies on sentence structure and meaning.

**F2. It does not reward length for its own sake.** *(Padding test)*
Adding neutral filler to make an answer longer **halved** that answer's win probability. It almost
never made it the winner. So the earlier observation that the model picks the longer answer 70% of
the time, against 61% for humans, reflects longer answers usually *containing more useful content*,
not word count. The model even penalises filler that is repetitive and adds no content.

**F3. It understands "equally good".** *(Identical test)*
Given two copies of the same answer, it predicts a tie on 99.5–100% of rows with exactly equal A and
B probabilities. Mean tie probability is 0.71 for the latest model (0.79 for the repeat run, 0.52 for text only).

**F4. It uses the question only a little. This is the main limitation.** *(No-prompt and wrong-prompt tests)*
Removing or swapping the prompt costs only about 1 accuracy point, although the change is
statistically real. The predicted winner changes on about 15% of rows. Most of its judgement comes
from the **answers themselves**: quality, structure, refusals, completeness. Checking whether an
answer fits the question contributes far less. Likely reasons:
- the prompt is capped at 96 tokens;
- the shared-encoder design has no direct A-versus-B interaction beyond the pooled vectors;
- a 22M-parameter encoder has limited reasoning capacity;
- many human preferences in this dataset are about style and helpfulness rather than strict
  relevance.

**F5. The skill comes from the text, and the result is stable.** *(Text-only check and repeat run)*
Text only scores 1.0066 against 1.0049 for the repeat run with the features (not a significant
difference). The repeat run (1.0049) is close to the latest model (1.0010) and agrees on 87.5% of rows.
All behaviour tests show the same pattern in every run.

**F6. No position bias, guaranteed by design.** *(Swap test, first model vs latest)*
The first DeBERTa picked the first-shown answer 72% of the time and never predicted "B wins". The
latest model's design makes swapping exact. This is the main improvement from the first model.

**F7. Where it is still weak.** *(Slice analysis, latest model)*
- Code: 45% accuracy.
- Answers of similar length: 46%.
- Multi-turn conversations: 47%.
- Long prompts: 49%.

These slices overlap, so they are tendencies rather than proven causes.

**F8. Why the ceiling is near 50%.**
- Ties are 31% of the labels.
- 15% of repeated answer pairs carry conflicting human labels.
- When the model is more than 70% confident, it is right 76% of the time. It knows when it knows.

---

## 6. One-slide summary

> **Tests on our first DeBERTa showed a position bias (it never predicted "B wins"), so we fine-tuned
> an order-symmetric DeBERTa and stress-tested it on 11,496 validation pairs with six controlled
> input changes.** Log loss improved from 1.078 to 1.001 and accuracy from 39% to 50% (chance 33%).
> The model reads meaning (shuffling words drops accuracy 11–15 points), is not fooled by padding
> (filler halves an answer's win probability), recognises ties (100% on identical answers) and has
> no position bias (exact by design). Its main limitation is weak use of the question: removing the
> prompt costs only about 1 point. A repeat run and a text-only run give the same picture.
> Blending it with the feature ensemble gives the best validation score (0.988) and, scored once on
> the held-out test, 0.996 log loss and 50.1% accuracy.

## 7. Limitations to state

- The behaviour tests use validation only; the local test was used once, for the final model's score.
- One repeat run and one text-only run; more runs would narrow the uncertainty.
- The latest model (Kaggle) and the repeat run (Mac) differ in precision and microbatch layout.
- The filler sentence in the padding test is one specific text; other padding could behave differently.
- The slice results are correlational; only the input-change tests are causal.
