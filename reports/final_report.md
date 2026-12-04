# Predicting Human Preference Between Chatbot Responses

**COMP 6721 Applied Artificial Intelligence · NLP-3**

**Concordia University · December 4, 2026**

**Varshain Gopichandar Sreedevi (40352125), Thanugundla Sumith Reddy (40350566), and Avani Dipakbhai Gajjar (40345876)**

## Abstract

Given a prompt and two chatbot responses, we predict the probabilities of three human judgments: A wins, B wins, or tie. We compared classical baselines, frozen MiniLM embeddings, DeBERTa fine-tuning, and Qwen LoRA on 11,496 validation examples from a fixed prompt-grouped split of 57,477 labeled comparisons. Swap-augmented numerical gradient boosting led the classical baselines at 1.01584 raw log loss and 48.48% accuracy. The first DeBERTa favored the first answer and reached 1.0777 log loss and 39.34% accuracy. The order-symmetric redesign reached 1.0010 raw log loss and 50.32% accuracy. The final fixed 0.5/0.5 blend of the latest DeBERTa and the stacked feature ensemble achieved **0.9878 log loss, 51.12% accuracy, and 0.5018 macro F1** in cross-fitted validation. On the **11,494-row held-out local test, scored once**, its validation-calibrated log loss was **0.9958 [95% CI 0.9867, 1.0045]**, with **50.14% accuracy and 0.4928 macro F1**. Ties remained the hardest class. The final discussion compares training budgets and reports how the exact-pair overlap affected the results.

## 1. Problem and research questions

The input is a user prompt and two existing chatbot answers. The target is the human preference label. This is supervised multiclass classification. We ask whether pretrained text representations or fine-tuned transformers improve on inexpensive text features, whether scoring both answer orders reduces positional sensitivity, and whether post-training calibration improves the probabilities.

We prioritize multiclass log loss because the output is a probability distribution. We also report accuracy, macro F1, class recall, and expected calibration error (ECE) to distinguish correct decisions from well-calibrated confidence.

## 2. Dataset and evaluation protocol

We used the [Kaggle LLM Classification Finetuning dataset](https://www.kaggle.com/competitions/llm-classification-finetuning/data). The 57,477 labeled comparisons include a prompt, responses A and B, and three winner indicators. The loader checks that each row has exactly one active label, parses multi-turn JSON, and joins the turns as text. It maps A wins to 0, B wins to 1, and tie to 2. IDs align predictions with examples. Model names are excluded from competition model features and used only in the shortcut diagnostic.

| Partition | Rows | A wins | B wins | Tie |
|---|---:|---:|---:|---:|
| Training | 34,487 | 12,039 | 11,791 | 10,657 |
| Validation | 11,496 | 4,013 | 3,931 | 3,552 |
| Local test | 11,494 | 4,012 | 3,930 | 3,552 |
| **Total** | **57,477** | **20,064** | **19,652** | **17,761** |

We used nested `StratifiedGroupKFold` with seed 42 to create a roughly 60/20/20 split. Grouping by the parsed prompt keeps identical prompts in one partition. The audit found zero prompt groups crossing partitions. Exact row assignments and the dataset fingerprint live in the shared v1 split files. The Kaggle competition test file is separate from our labeled local test partition.

Raw CSV cells were populated, but 30 A responses and 33 B responses were empty after parsing. We checked exact repeats using two keys. Both keys treat reversed answer order as the same pair; the strict audit maps the winner label to that canonical order.

| Exact-match definition | What is matched | Audit result |
|---|---|---|
| Strict | Same parsed prompt and same unordered answer texts | 39 repeated groups (123 rows), including 6 groups with conflicting labels. Zero groups or rows crossed partitions. |
| Response-text only | Same unordered parsed, joined answer texts, regardless of prompt | 27 groups crossed partitions (196 rows: 94 training, 53 validation, 49 test). |

Most affected rows contained greetings, blanks, or placeholders. The Qwen LoRA validation sensitivity check removed all 53 response-text-only overlaps with another partition; log loss rose by 0.0005–0.0008 across configurations. The frozen MiniLM check removed the narrower set of 46 validation rows whose answer pair also appeared in **training**; accuracy changed from 43.07% to 42.96% and log loss from 1.10624 to 1.10766. The held-out sensitivity check uses the response-text-only key and excludes the 49 test rows whose pair also occurs in training or validation. Near-duplicate, user, and session overlap remain unverified. See the [pair-overlap audit](../results/metrics/pair_overlap_audit.json), [validation sensitivity evidence](../results/metrics/ties_and_duplicates.json), and [Lab 04 audit](../results/metrics/lab04_report_evidence.json).

**Model selection and calibration.** The logistic-regression experiments selected regularization using three prompt-grouped folds inside training where applicable. MiniLM tuning fit the scaler separately for each fold. Classical TF-IDF vocabulary and IDF were fit on the full training partition before its classifier CV, so CV fold holdouts contributed unlabeled text statistics. The shared validation partition was external to that feature fitting. Calibration used temperature scaling with two prompt-grouped validation folds. One fold supplied the temperature and the other supplied the scores, then the roles reversed.

**Metrics.** Log loss averages the negative log probability of the true class. Accuracy counts correct top predictions. Macro F1 gives equal weight to the F1 score of each class. Recall measures the proportion of actual examples of a class recovered by the model. Top-label ECE summarizes the gap between confidence and accuracy across confidence bins.

## 3. Methods

| Model family | Representation | Training |
|---|---|---|
| Class prior | Training label frequencies | Constant probabilities on every example |
| Numerical LR and histogram gradient boosting | Answer lengths, formatting, refusal cues, prompt-response overlap, and other comparison features | Logistic regression or boosted trees |
| TF-IDF + LR | Word features from up to the first 5,000 characters of each answer | Regularized logistic regression |
| Frozen MiniLM + LR | Chunk-pooled prompt and answer embeddings plus comparison features | Train the classifier and scaler while keeping the encoder fixed |
| DeBERTa-v3-xsmall, first run | Prompt and both answers in one token sequence | Update the pretrained encoder and a three-way classification head |
| DeBERTa-v3-xsmall, order-symmetric | Prompt + answer A and prompt + answer B, each through one shared encoder | Update the encoder, a feature projection and a symmetric A/B/tie head |
| Qwen2.5-0.5B LoRA | Prompt and both answers in one token sequence | Train low-rank adapters and a three-way classification head |

### Classical baselines and answer-order handling

The class prior predicts A as the most likely class for every row. The numerical models can use length and formatting directly, and boosted trees can learn nonlinear interactions. TF-IDF weights words and phrases by their frequency within a response and across training documents. The classical plain variants use the original answer order. Their swap variants use both orders during training with A/B labels exchanged and ties unchanged. At inference, they map the reversed probabilities back to the original label order and average the two outputs. Classical aggregate results use seeds 42, 43, and 44. See [baseline methods](avani_methods.md).

### Frozen embeddings and classifier tuning

The pinned MiniLM encoder produces 384 dimensions per text. We split long text into chunks of up to 254 content tokens, normalize the chunk vectors, and combine them by a token-count-weighted mean followed by normalization. The classifier receives the prompt and answer embeddings, absolute answer differences, prompt-answer products, and three cosine similarities, for 2,307 features. The first run used fixed `C = 1`. Tuning read 131,525 unique cached vectors and used the same three prompt-grouped training folds for every candidate. The selected classifier was refit on all training rows.

| C | Mean training-CV log loss |
|---:|---:|
| **0.001** | **1.097804** |
| 0.01 | 1.148724 |
| 0.1 | 1.169422 |
| 1.0 | 1.172805 |

The selected C was the smallest value in the grid. Both reported MiniLM variants use one seed and the same feature design. See the [original embedding experiment](embedding_experiment.md) and [tuning report](embedding_tuning.md).

### Full DeBERTa fine-tuning

The 70.8M-parameter DeBERTa-v3-xsmall model reads the prompt and both answers together with separator tokens. The input budget is 256 tokens, including special tokens. The prompt receives up to 64 tokens and the answers share the remainder. Truncated fields retain their beginning and end. About one-third of the original answer tokens were retained across training and validation.

We trained all encoder weights and a new three-class head for two fixed epochs on all 34,487 training examples. We used seed 42, AdamW at 0.00002, 0.01 weight decay, an effective batch of 32, and a linear schedule with 10% warm-up. The precision pilot found instability with half precision. The full run used float32 on the Mac GPU and completed 2,156 optimizer updates. A later inference pass scored reversed answers with the same checkpoint. See the [DeBERTa experiment](deberta_training.md).

### Order-symmetric DeBERTa

The redesigned model encodes `[CLS] prompt [SEP] answer [SEP]` once for answer A and once for answer B with the same DeBERTa-v3-xsmall encoder. Each side gets up to 512 tokens, the prompt up to 96. Each side is mean-pooled and joined with a small projection of 16 standardised per-answer features and 3 shared features from `src/features.py`. The win score for A is a function of (A, B); the win score for B is the same function applied to (B, A); the tie score uses only order-free combinations (sum, absolute difference, product). Swapping A and B therefore swaps the two win probabilities exactly.

Training used all 34,487 training rows for two fixed epochs (4,312 updates of 16 pairs), AdamW with layer-wise learning-rate decay (encoder 3e-5, decay 0.9 per layer, head 5e-4) and a cosine schedule with 6% warm-up. Length-grouped batches reduced padding. No hyperparameter was selected on validation, and validation was scored once per run. The latest model was fine-tuned with mixed precision on a Kaggle T4 GPU (seed 43, 55 min). Two checks used the same settings: a repeat run in float32 on the Mac GPU (seed 42, 8.3 h, 1.0049 log loss) and a text-only run without the hand-crafted features (1.0066, not significantly different). Temperature scaling was cross-fitted over prompt-grouped validation folds. The final blend used fixed equal weights. See the [order-symmetric DeBERTa report](deberta_pairwise.md).

### Qwen LoRA fine-tuning

Varshain trained Qwen2.5-0.5B on 8,000 sampled training rows per seed and evaluated each run on all 11,496 validation rows. LoRA uses rank 16, alpha 32, and dropout 0.05 on the linear layers. The zero-initialized classification head is trained in full. The run trains about 8.82M of 502.87M parameters, uses a bfloat16 base model and float32 adapters and head, and completes 250 optimizer updates per run on an RTX 3050. The optimizer is AdamW at 0.0001 with 0.01 weight decay and a cosine schedule with 5% warm-up.

All four variants (plain 512 tokens; swap 256, 512 and 1,024 tokens) use three seeds: 42, 43 and 44. The swap variant randomizes order during training, remaps labels, and averages both orders at inference. All result files were checked against the shared validation IDs and labels and their headline metrics were recomputed. The 1.5B dry run and QLoRA pilot are excluded from the comparison. If the separate Qwen2.5-1.5B run finishes, it will be reported as its own row next to these 0.5B results, with its training fraction, maximum length and seed count stated. See [LoRA methods](lora_section.md) and the [LoRA results](lora_results.md).

### Training conditions by model

| Model | Training rows and schedule | Input budget | Trainable parameters | Hardware, precision, and time per run | Selection | Seeds |
|---|---|---|---|---|---|---|
| Numeric LR and gradient boosting | 34,487; twice with swap augmentation. LR fit to convergence; boosting 200 iterations | 51 full-text features | LR coefficients; 200 trees with up to 15 leaves each | CPU; time unrecorded | LR C by grouped training CV; boosting settings fixed | 3 |
| TF-IDF + LR | 34,487; twice with swap augmentation. Fit to convergence | First 5,000 characters per answer; up to 50,000 words and word bigrams | LR coefficients | CPU; time unrecorded | C by grouped training CV | 3 |
| Frozen MiniLM + LR | 34,487; fit classifier on frozen embeddings | All input tokens in 254-token content chunks; pooled into 2,307 classifier features | Classifier only | Tuning about 65 s on CPU; encoding time unrecorded | C = 0.001 by grouped training CV | 1 |
| First DeBERTa-v3-xsmall | 34,487; 2 epochs, 2,156 updates, batch 32 | 256 tokens total, prompt capped at 64; about one third of answer tokens kept | All 70.8M | Mac GPU, float32; 1.4 h | Fixed in advance | 1 |
| Order-symmetric DeBERTa-v3-xsmall | 34,487; 2 epochs, 4,312 updates, batch 16 pairs | 512 tokens per prompt–answer input, prompt capped at 96; 19 engineered features in full runs | All 71.5M in full runs | Mac GPU float32, 8.3 h; Kaggle T4 fp16, about 55 min | Fixed training settings; final blend weights fixed at 0.5/0.5 | 2 full + 1 text-only |
| Qwen2.5-0.5B LoRA | 8,000 (23% of train); 1 epoch, 250 updates, batch 32 | 256, 512, or 1,024 tokens total; prompt capped at 256 | 8.8M of 502.9M (1.75%) | 4 GB RTX 3050, bf16 autocast and gradient checkpointing; typically 16, 26, or 41 min by length | Fixed in advance | 3 per setting |

The DeBERTa and LoRA runs differ in data volume, token budget, update count, trainable parameter share, and hardware. The results compare complete configurations. The LoRA length and swap comparisons hold the data and training-step budgets fixed and more directly measure those choices. The two full order-symmetric DeBERTa runs also differ in seed, precision, and the arrangement of microbatches, so their gap cannot be attributed to one of these factors. See Varshain’s [training-conditions analysis](training_conditions_and_ties.md) for details.

## 4. Validation results

All rows use the original shared validation set. Where three seeds were run, the table reports their mean. An empty calibrated entry means a corresponding score was unavailable. The DeBERTa average uses the original model with two inference orders. The order-symmetric DeBERTa rows report seeds 42 and 43 (1.00495 and 1.00102 raw). The final blend uses fixed 0.5/0.5 weights, with temperature fitted on the other prompt-grouped validation folds (five-fold cross-fitting); the stacked feature ensemble alone scores 1.00086 raw.

| Model and configuration | Runs | Raw log loss ↓ | Calibrated log loss ↓ | Accuracy ↑ | Macro F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Class prior | Fixed | 1.09722 | — | 34.91% | 0.1725 |
| **Numerical boosting, swap** | **3** | **1.01584** | **1.01534** | **48.48%** | **0.4750** |
| Numerical boosting, plain | 3 | 1.01913 | 1.01871 | 48.29% | 0.4729 |
| Numerical LR, swap | 3 | 1.03510 | 1.03507 | 47.56% | 0.4596 |
| Numerical LR, plain | 3 | 1.03518 | 1.03524 | 47.43% | 0.4580 |
| TF-IDF + LR, swap | 3 | 1.04690 | 1.04291 | 46.62% | 0.4621 |
| TF-IDF + LR, plain | 3 | 1.05483 | 1.05212 | 44.17% | 0.4370 |
| MiniLM + LR, fixed C | 1 | 1.10624 | 1.06322 | 43.07% | 0.4285 |
| MiniLM + LR, tuned C | 1 | 1.07574 | 1.06015 | 43.72% | 0.4349 |
| DeBERTa, original order | 1 | 1.0777 | 1.07648 | 39.34% | 0.3077 |
| DeBERTa, both orders averaged | 1 | 1.07770 | — | 42.50% | 0.4248 |
| **Latest DeBERTa (order-symmetric)** | **1** | **1.0010** | **0.99827** | **50.32%** | **0.4937** |
| **Final model: latest DeBERTa + stacked features, fixed 0.5/0.5 blend** | 1 | — | **0.9878** | **51.12%** | **0.5018** |
| Qwen LoRA, plain, 512 tokens | 3 | 1.06780 | 1.06774 | 41.87% | 0.4130 |
| Qwen LoRA, swap, 256 tokens | 3 | 1.07782 | 1.07694 | 40.63% | 0.4052 |
| Qwen LoRA, swap, 512 tokens | 3 | 1.05921 | 1.05546 | 43.86% | 0.4357 |
| Qwen LoRA, swap, 1,024 tokens | 3 | 1.04206 | 1.03632 | 46.70% | 0.4572 |

Swap-augmented numerical boosting reduced validation log loss by 0.08138, or 7.42%, relative to the class prior. Its raw log-loss standard deviation across three seeds was 0.00018. MiniLM tuning improved raw log loss by 0.03050 and accuracy by 0.65 percentage points compared with fixed C. The calibrated MiniLM improvement was smaller. The best Qwen variant (1,024 tokens, three-seed mean) trailed numerical boosting by 0.02622 raw log-loss points. The order-symmetric DeBERTa improved on the first DeBERTa run by 0.0747 raw log loss and 10.8 accuracy points, and on swap-augmented numerical boosting by 0.0129. In a paired prompt-group bootstrap for seed 42, the difference against boosting was −0.0108, 95% CI [−0.019, −0.002]. Removing the hand-crafted features changed log loss by only +0.0017, 95% CI [−0.005, +0.007]. The comparisons cover the configurations and compute budgets evaluated in this project.

### Final model on the held-out local test

The final model was fixed before the test was opened: the latest DeBERTa and the stacked feature ensemble averaged with fixed equal weights (0.5/0.5), followed by a temperature of 0.9452 fitted on validation. Both members produced test probabilities from their saved weights without refitting (`scripts/predict_test_deberta.py`, `scripts/predict_test_stacked.py`). Each first re-predicted validation rows and matched its saved validation predictions. The DeBERTa test predictions from a Kaggle T4 and from the Mac agreed to within 1e-6. The blend was then scored **once** using the guarded `scripts/run_local_test.py` runner. See the [saved test result](../results/metrics/local_test_final_blend.json).

| Final model, local test | Rows | Log loss ↓ [95% CI] | Accuracy ↑ | Macro F1 ↑ | F1 A / B / tie |
|---|---:|---:|---:|---:|---|
| **DeBERTa + stacked, 0.5/0.5, T = 0.9452** | 11,494 | **0.9958** [0.9867, 1.0045] | **50.14%** | **0.4928** | 0.538 / 0.537 / 0.403 |
| Same, without cross-split duplicate pairs | 11,445 | 0.9975 | 50.05% | 0.4913 | — |
| Class prior (reference) | 11,494 | 1.0972 | 34.91% | 0.1725 | — |
| *Validation, for comparison (cross-fitted)* | 11,496 | 0.9878 | 51.12% | 0.5018 | — |

- **Generalisation:** the test log loss is 0.008 higher than the validation estimate and accuracy is one point lower. That small gap is expected, because the design of the latest DeBERTa was informed by validation diagnostics.
- **Sensitivity to exact overlap.** Using the response-text-only definition in Section 2, excluding the 49 test rows whose unordered answer pair also occurs in training or validation increases log loss by 0.0017 and lowers accuracy by 0.09 percentage points.
- **Calibration holds:** top-label calibration error is 0.010. The validation temperature changed test log loss by only 0.0001.

## 5. Calibration and answer-order bias

Temperature scaling adjusts the confidence of nonuniform probability distributions. It preserves the highest-ranked class, so it leaves accuracy and macro F1 unchanged within each reported configuration. Top-label ECE fell from 0.0596 to 0.0096 for tuned MiniLM, from 0.0137 to 0.0079 for original-order DeBERTa, and from 0.0154 to 0.0091 for swap-augmented numerical boosting. Log loss and ECE measure different properties. For example, plain numerical LR slightly improved ECE while its calibrated log loss rose slightly.

| DeBERTa inference | Predicted A / B / tie | Accuracy | B-win recall | Macro F1 |
|---|---|---:|---:|---:|
| Original order | 8,296 / 0 / 3,200 | 39.34% | 0.00% | 0.3077 |
| Reversed order, mapped back | 0 / 8,289 / 3,207 | 38.53% | 76.90% | 0.3036 |
| Average of both orders | 4,104 / 4,032 / 3,360 | 42.50% | 43.17% | 0.4248 |

DeBERTa favored whichever answer was displayed first about 72% of the time. After remapping the reversed predictions, 73.17% of top predictions changed. Averaging recovered B-win predictions and improved accuracy by 3.17 percentage points. Raw log loss moved from 1.07765 to 1.07770. This is evidence of positional sensitivity, but it does not establish how much of the overall error comes from truncation, optimization, or model capacity. The order-symmetric redesign addresses this by construction. Its head scores A against B with the same function it uses for B against A, so on all 11,496 validation rows the largest change in any probability after swapping was below 3e-8.

For Qwen at 512 tokens, the combined swap procedure improved raw log loss by 0.00859 versus plain, measured across the three shared seeds. The prompt-group bootstrap interval was [0.00637, 0.01074]. Averaged over the three seeds, increasing the cap from 256 to 512 improved raw log loss by 0.01861, and increasing it from 512 to 1,024 improved it by 0.01715. Longer input helped in every seed. At those lengths, 78.2%, 53.2%, and 15.8% of validation examples were truncated. The length comparisons match training steps. The individual forward passes of the Qwen swap-trained models changed their top class on 47–60% of pairs after exchanging the answers and mapping labels back. The reported swap-averaged scores combine the two passes. Longer inputs cost more compute.

See the [DeBERTa swap audit](../results/deberta_v3_xsmall/metrics/answer_order.json), [calibration results](../results/deberta_v3_xsmall/metrics/calibration_study.json), and [LoRA summary](../results/metrics/lora_summary.json).

## 6. Data efficiency, shortcuts, and errors

| Training fraction | Approx. rows | Numerical boosting log loss | TF-IDF + LR log loss |
|---:|---:|---:|---:|
| 10% | 3,449 | 1.05483 | 1.08111 |
| 25% | 8,622 | 1.02208 | 1.08572 |
| 50% | 17,244 | 1.01965 | 1.10229 |
| 100% | 34,487 | 1.01614 | 1.11590 |

Numerical boosting improved as training data increased. The TF-IDF learning curve uses a fixed C different from the main comparison and fits vocabulary and IDF on the full training partition before taking subsets. Its result describes that setup and does not establish that additional data harms TF-IDF.

In the label-filtering experiment, dropping the lowest-support 5% of training labels increased boosting log loss from 1.01652 to 1.03278. Dropping 20% increased it to 1.17479. A model's disagreement with a label can reflect either annotation ambiguity or a model error, and filtering reduced performance under these settings.

The longer-answer rule reached 43.42% accuracy, and logistic regression on answer length difference alone scored 1.07758 log loss. A chatbot-identity diagnostic obtained 1.05022 log loss. These indicate that the labels correlate with shortcut features. The baseline error analysis found code blocks and long formatted answers among the difficult slices. For the plain models at seed 42, tie recall was 32.1% for numerical boosting, 26.7% for numerical LR, and 34.4% for TF-IDF.

**How the latest DeBERTa behaves.** The latest model re-scored all 11,496 validation rows with one input change at a time, and the same tests were repeated on the repeat run and the text-only run. Nothing was retrained, so each difference is caused by that change.

| Input change | Accuracy change (latest / repeat run / text only) | What it shows |
|---|---|---|
| Remove the prompt | −1.0 / −0.8 / −0.7 points | The prompt is used, but only weakly |
| Give each pair another row's prompt | −1.2 / −1.0 / −1.3 points | Same |
| Pad the shorter answer with neutral filler | −3.0 / −2.7 / −3.2 points; padded answer's win probability 0.27 → 0.14 | Length alone is not rewarded |
| Shuffle the words inside each answer | −15.3 / −10.7 / −14.6 points; "tie" predicted on 70–83% of rows | It reads word order and meaning |
| Replace answer B with a copy of A | "tie" predicted on 99.5–100% of rows | It recognises equal answers |

On the ordinary data, when the model picks a winner it picks the longer answer 70% of the time, against 61% for human raters. It is weakest on answers containing code (45.2% accuracy), answers of similar length (46.4%) and multi-turn conversations (47.3%). When its top probability exceeds 0.7 it is correct 76% of the time. See the [behaviour keynote](deberta_behaviour_keynote.md).

### Why ties are hard to predict

Ties are 30.9% of the validation labels. Every model in the table predicts them less often than that. For models that predict all three classes, tie F1 is lower than either win-class F1.

| Model (validation) | F1 A / B / tie | Tie recall | Share predicted as tie | Mean P(tie) on true ties / other rows |
|---|---|---:|---:|---|
| First DeBERTa | 0.506 / 0.000 / 0.417 | 39.7% | 27.8% | 0.362 / 0.305 |
| Latest DeBERTa | 0.541 / 0.543 / 0.397 | 34.4% | 22.7% | 0.372 / 0.296 |
| Stacked ensemble | 0.538 / 0.533 / 0.391 | 33.6% | 22.1% | 0.352 / 0.287 |
| Qwen LoRA, swap, 1,024 tokens (seed 42) | 0.512 / 0.516 / 0.346 | 27.2% | 17.8% | 0.315 / 0.281 |
| MiniLM + LR, tuned | 0.461 / 0.444 / 0.400 | 37.7% | 27.4% | 0.347 / 0.291 |

The first DeBERTa never predicted B, so its higher tie F1 came with poor class coverage. Across the three-seed Qwen configurations, tie probabilities averaged 0.327–0.339 on true ties and 0.296–0.309 on other rows, with tie AUC of 0.597–0.631. When tie and win probabilities are close, the highest-probability rule can give a win class the decision. Log loss measures the probabilities assigned to all three outcomes, so tie recall adds information.

Similar length is a weak cue. Ties occur in 36.3% of the most similar-length quarter and 26.2% of the most different-length quarter across training and validation; the length gap alone gives a tie AUC of 0.559. Identical answers are easier: the order-symmetric DeBERTa runs predicted a tie in 99.5–100% of these controlled replacements. In regular data, different responses can merit a tie for different reasons, including two strong answers or two weak ones. The strict audit's conflicting labels show that text-identical comparisons sometimes have different recorded votes. The dataset has no rater-level agreement measurements, so the effect of rater disagreement on tie performance remains uncertain.

The same gap appears on the held-out test. The final blend predicted ties in 22.9% of rows compared with 30.9% of labels, and tie F1 was 0.403 compared with 0.538 for A and 0.537 for B. See the [tie diagnostics](../results/metrics/ties_and_duplicates.json) and [saved final test metrics](../results/metrics/local_test_final_blend.json).

![Validation learning curves for numerical boosting and TF-IDF](../results/figures/learning_curves.png)

See [Avani’s evaluation report](avani_results.md) and the [error-analysis summary](../results/metrics/error_analysis_summary.json).

## 7. Limitations and conclusion

- **Data overlap and validation use.** The v1 split contains exact response-text overlaps as defined in Section 2. The team used validation diagnostics for development and fitted calibration within validation folds. The held-out local test was scored once for the fixed final model.
- **Different input and training budgets.** Numerical models use full-text features. MiniLM pools chunks. TF-IDF and the fine-tuned transformers use different truncation policies. Qwen used a training subset while DeBERTa used the full training partition. These differences help explain why the table evaluates complete configurations rather than the isolated effect of architecture.
- **Limited repeatability across seeds.** The classical baseline and main LoRA configuration each used three seeds. The latest DeBERTa has one repeat run and one text-only run; the first DeBERTa run used one; every LoRA configuration uses three. A DeBERTa length ablation and a full QLoRA evaluation remain open.

On the shared validation set, the order-symmetric DeBERTa is the strongest single model, and its blend with the stacked feature ensemble is the strongest configuration overall. Among the classical baselines, swap-augmented numerical boosting is strongest. Tuning and calibration improved MiniLM. Longer context and the combined swap procedure helped Qwen LoRA in the measured settings. For DeBERTa, reading the prompt with each answer through a shared encoder removed position bias and raised accuracy from 39.34% to 50.32%; its main remaining limitation is weak use of the prompt. On the held-out local test, scored once, the final blend reached 0.9958 log loss and 50.14% accuracy against 1.0972 and 34.91% for the class prior. A Kaggle leaderboard score is the remaining optional step.

## 8. Team contributions and reproduction

| Member | Contributions |
|---|---|
| Varshain Gopichandar Sreedevi | Data preparation, exploratory audit, grouped split, Qwen LoRA training, swap and truncation studies |
| Thanugundla Sumith Reddy | Frozen MiniLM experiments, training-only classifier tuning, DeBERTa full fine-tuning and answer-order audit, latest order-symmetric DeBERTa with a repeat run and text-only check, cross-fitted blending, behaviour tests |
| Avani Dipakbhai Gajjar | Numerical and TF-IDF baselines, calibration, shortcut and error analysis, data efficiency and submission tooling |

Use the exact v1 assignments and the matching Kaggle training file to reproduce the experiments. See the [repository instructions](../README.md) for setup, dependencies, and hardware options. Store new outputs in fresh directories when reproducing existing neural results. Prediction files use the order A wins, B wins, tie, with aligned IDs and true labels.

| Component | Entry points and artifacts |
|---|---|
| Data preparation and baseline | [Split implementation](../src/baseline.py), [audit evidence](../results/metrics/lab04_report_evidence.json), [baseline runner](../scripts/run_baselines.py) |
| MiniLM | [Original run](../scripts/run_embeddings_original.py), [tuning](../scripts/tune_embeddings.py), [tuned validation metrics](../results/embedding_tuning/metrics/embeddings_minilm_chunkmean_tuned_validation.json) |
| DeBERTa | [Fine-tuning](../scripts/train_deberta.py), [swap audit](../scripts/check_deberta_swap.py), [validation metrics](../results/deberta_v3_xsmall/metrics/validation.json) |
| Order-symmetric DeBERTa | [Training](../scripts/train_pairwise_deberta.py), [blend](../scripts/crossfit_blend.py), [behaviour tests](../scripts/behaviour_tests.py), [report](deberta_pairwise.md), [keynote](deberta_behaviour_keynote.md) |
| Qwen LoRA | [Training](../scripts/run_lora.py), [experiment grid](../scripts/run_lora_experiments.sh), [aggregated results](../results/metrics/lora_summary.json) |
| Evaluation | [Calibration](../scripts/run_calibration.py), [bias analysis](../scripts/run_bias_analysis.py), [data efficiency](../scripts/run_data_efficiency.py), [local test runner](../scripts/run_local_test.py), [Kaggle CSV generation](../scripts/make_submission.py) |

Model references include the [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), the [DeBERTaV3 paper](https://arxiv.org/abs/2111.09543), the [Qwen2.5-0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B), and the [LoRA paper](https://arxiv.org/abs/2106.09685).
