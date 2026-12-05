# Training conditions, ties and duplicate response pairs (final report additions)

Answers three points from the TA feedback: the differences in training conditions between the models, why ties are hard to predict, and how much the cross-partition duplicate response pairs matter. All numbers are on the 11,496-row validation partition; the local test partition was not scored. Tie and duplicate numbers come from `scripts/analyze_ties_duplicates.py` (`results/metrics/ties_and_duplicates.json`). Training settings come from each model's run configuration and report.

## 1. Training conditions of each model

| Model | Training rows seen | Training length | Input the model sees | Trainable parameters | Hardware and precision | Time per run | Hyperparameters | Seeds |
|---|---|---|---|---|---|---|---|---:|
| Numeric LR and gradient boosting | 34,487 (twice that with swap augmentation) | Fit to convergence; boosting 200 iterations | 51 hand-built features from the full text of both answers | Coefficients; 200 trees of 15 leaves | CPU (scikit-learn; machine not recorded) | Not recorded | LR: C by 3-fold prompt-grouped CV inside train; boosting fixed | 3 |
| TF-IDF + LR | 34,487 (twice with swap) | Fit to convergence | First 5,000 characters of each answer, 50,000 word 1–2-gram features | Coefficients | CPU | Not recorded | C by grouped CV inside train | 3 |
| Frozen MiniLM + LR | 34,487 | Classifier only; encoder frozen | All tokens of prompt and answers, in 254-token chunks, pooled to 2,307 features | Classifier only | CPU; tuning run took about 65 s | Encoding time not recorded | C by grouped CV inside train (0.001) | 1 |
| DeBERTa-v3-xsmall, first run | 34,487 | 2 epochs, 2,156 updates (batch 32) | One sequence of 256 tokens, prompt at most 64; about one third of answer tokens kept | All 70.8M | Mac GPU, float32 | 1.4 h | Fixed in advance | 1 |
| DeBERTa-v3-xsmall, pairwise (latest) | 34,487 | 2 epochs, 4,312 updates (batch 16 pairs) | Prompt + each answer separately, 512 tokens per side (prompt at most 96), plus 19 hand-built features | All 71.5M | Latest run (seed 43) and a text-only run: Kaggle T4, fp16 mixed precision. Repeat run (seed 42): Mac GPU, float32 | 55 min on the T4, 8.3 h on the Mac | Fixed in advance; blend weights fixed at 0.5/0.5 | 1 (+1 repeat, +1 text-only) |
| Qwen2.5-0.5B LoRA | **8,000** (23% of train, seeded subset) | **1 epoch, 250 updates** (batch 32) | One sequence of 256, 512 or 1,024 tokens, prompt at most 256 | 8.8M of 502.9M (1.75%) | 4 GB laptop GPU (RTX 3050), bf16 autocast, gradient checkpointing | Typically 16, 26 and 41 min for 256, 512 and 1,024 tokens (two runs were slower because the laptop slept or ran short of memory) | Fixed in advance | 3 per setting |
| Qwen2.5-1.5B QLoRA (Avani, Kaggle) | 3,462 (10% of train) shown in both A/B orders = 6,924 examples | 1 epoch, about 216 updates (batch 2 × 16 accumulation) | One sequence of 512 tokens | 18.5M of 1.56B (1.18%), 4-bit base | Kaggle T4 GPUs, bf16 as logged | About 5 h 54 min | Fixed in advance | 1 |

**What differs and why it matters.**

* **Amount of training.** The DeBERTa models saw all 34,487 training rows for two epochs (2,156 and 4,312 updates). My LoRA models saw 8,000 rows for one epoch (250 updates), because my GPU limited each run to under an hour; Avani's 1.5B QLoRA run saw 3,462 rows in both orders (about 216 updates) in under six hours on a Kaggle T4. The LoRA-versus-DeBERTa gap (1.0421 against 1.003) is therefore confounded with the amount of training, and we cannot say how much of it is the architecture. The data-efficiency curve for gradient boosting shows most of its gain by 25% of the data (1.0548 at 10%, 1.0221 at 25%, 1.0161 at 100%), so data alone may not be the whole story, but that curve is for a different model.
* **What is trained.** DeBERTa updates every weight (about 71M). LoRA trains 1.75% of a 503M-parameter model. The classical models fit a few hundred to tens of thousands of coefficients on fixed features, and the MiniLM encoder never changes.
* **How much text the model reads.** The numeric features use the full text; TF-IDF the first 5,000 characters; MiniLM all tokens in chunks; the first DeBERTa 256 tokens in total; the pairwise DeBERTa 512 per answer; LoRA 256 to 1,024. At 512 tokens, 53% of validation examples are cut for LoRA. Part of the Qwen gain from 256 to 1,024 tokens is therefore less truncation.
* **Order handling.** Swap augmentation and both-order averaging are used for the classical swap variants and for LoRA. The first DeBERTa had none (and favoured the first answer 72% of the time). The pairwise DeBERTa is order-symmetric by construction.
* **Precision and hardware.** DeBERTa was trained in float32 on a Mac after a pilot showed instability in half precision, then in fp16 on Kaggle. The latest run (seed 43, T4) differs from the float32 repeat run (seed 42, Mac) by −0.0039 log loss (95% interval −0.0072 to −0.0001), and that difference mixes seed, precision and batch layout (4 × 4 against 2 × 8), so it cannot be attributed to any one of them. LoRA used bf16 on a laptop GPU.
* **Selection.** Regularisation for the logistic-regression models was chosen by prompt-grouped cross-validation inside train. The neural models used settings fixed before any validation score was seen. Blend weights and temperatures were cross-fitted by prompt group inside validation.

Taken together, the results table compares complete configurations under unequal budgets, not architectures under equal conditions. The comparison that is closest to controlled is within one family (for example swap against plain LoRA, or 256 against 512 against 1,024 tokens, with the same steps and data).

## 2. Why the models struggle with ties

A tie is 30.9% of the labels (A wins 34.9%, B wins 34.2%), yet every model finds it the hardest class. The evidence we have:

| Measurement (validation rows unless noted) | Result |
|---|---|
| Tie rate when the two answers have a very similar length (most similar quarter; train and validation labels) | 36.3% |
| Tie rate when the lengths differ most (largest quarter; train and validation labels) | 26.2% |
| AUC of the length gap alone for finding ties (0.5 = chance) | 0.559 |
| AUC of the LoRA tie probability (four configurations) | 0.597 to 0.631 |
| Mean tie probability the LoRA models give to true ties against other rows | 0.327 to 0.339 against 0.296 to 0.309 |
| Share of rows the LoRA models predict as tie (true share 30.9%) | 20.6% to 27.6% |
| Tie recall / precision / F1 of the LoRA models | 0.31 to 0.38 / 0.42 to 0.46 / 0.37 to 0.40 |
| Tie F1 of other models (team reports) | numeric boosting 0.385, stacked ensemble 0.391, pairwise DeBERTa runs 0.397 to 0.424 |

1. **The tie probability barely separates ties from other rows.** The models give true ties a tie probability of about 0.33, against about 0.31 for everything else, and the class prior is 0.309. The tie probability stays close to the prior, so it rarely becomes the largest of the three, which is why ties are under-predicted (21% to 28% of rows against 31%).
2. **The observable signal for a tie is weak.** Ties are more common when the two answers have similar length, but only from 36% to 26% across the whole range, and the length gap alone has an AUC of 0.56. A tie therefore cannot be read off length or style.
3. **Every model family lands in the same place.** Tie F1 is roughly 0.37 to 0.42 for gradient boosting, the stacked ensemble, DeBERTa and LoRA alike. When very different models cap out at the same level, the likely limit is the labels, not the model. A tie label means a human judged neither answer clearly better, which includes two good answers, two poor answers and genuine disagreement between raters. We have no inter-annotator agreement data, so this is an inference, not a measurement.
4. **The decision rule adds to the effect.** The predicted class is the largest of three probabilities. A tie wins only when the evidence for both A and B is low and balanced, so a model that is uncertain about the winner often still prefers one side slightly over the tie.
5. **Where ties are easy.** The order-symmetric DeBERTa predicts a tie on 99.5% to 100% of rows when answer B is replaced by a copy of A. Exact equality is therefore recognised, but it is rare in the data.

We did not test remedies such as a tie-specific threshold or a loss that weights ties. A tie threshold would raise tie recall but cost accuracy on the other classes, and the main metric, log loss, is already optimised over all three probabilities.

## 3. Duplicate response pairs across partitions

Avani's pair-overlap audit (`results/metrics/pair_overlap_audit.json`) separates two definitions. Under the strict one (same prompt and same response pair) no group crosses a partition. Under the loose one (the response pair alone, ignoring the prompt) 27 groups, 196 rows, appear in more than one partition: 94 rows in train, 53 in validation and 49 in test. Most of the loose overlap is generic replies such as greetings and blanks that follow different prompts, which is why it is much less worrying than a true prompt-level leak. We did not change the split, because that would invalidate every finished run and every comparison. Instead we measured the effect on validation scores.

| Check | Result |
|---|---|
| Validation rows in a cross-partition response-pair group | 53 of 11,496 (0.46%) |
| Of these, rows whose pair also occurs in training | 46 |
| LoRA log loss with and without those 53 rows (four configurations, three seeds each) | Without them the log loss is 0.0005 to 0.0008 higher |
| Frozen MiniLM (team check, 46 rows removed) | Accuracy 43.07% to 42.96%, log loss 1.10624 to 1.10766 |

Removing the 53 rows moves the LoRA log loss by less than 0.001, which is smaller than the seed-to-seed standard deviation (0.003 to 0.009) and far smaller than the gaps we interpret (0.017 to 0.019 between lengths, 0.009 for swap augmentation). The direction is that the duplicated rows were slightly easier, so the effect is a small optimism, not a reversal. Most affected rows are greetings, blanks and placeholders. The check covers exact answer pairs only. Near-duplicates and shared users or sessions cannot be checked because the file has no such identifiers.

For the final model, the one-shot local test result should be reported twice, with and without the test rows in these groups, so the effect is visible on the held-out data as well.
