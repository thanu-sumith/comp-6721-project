# Ready-to-paste inserts for the team report and presentation (Varshain's LoRA part)

All numbers are validation (11,496 rows), from `reports/lora_results.md` and `results/metrics/lora_summary.json`. Mean ± standard deviation over seeds 42, 43, 44. The local test partition was not scored. These are drafts for the shared report; the shared report itself (`NLP3_Progress_Report.pdf`) was written by a teammate and has not been edited.

## 1. Results-table rows (replace the `Qwen2.5-1.5B LoRA [TBD]` row)

| Method | Val log loss | Accuracy | Macro F1 | ECE (raw) |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B LoRA, swap-aug, 512 tokens | 1.0592 ± 0.0088 | 43.86% | 0.4357 | 0.0330 |
| Qwen2.5-0.5B LoRA, swap-aug, 1024 tokens | 1.0421 ± 0.0049 | 46.70% | 0.4572 | 0.0425 |
| Qwen2.5-1.5B QLoRA, 512 tokens, 3,462 rows, 1 seed (Avani's Kaggle run) | 1.0658 | 43.10% | not available | not available |

Truncation-length ablation (swap-aug, 3 seeds each): 256 tokens 1.0778 ± 0.0029; 512 tokens 1.0592 ± 0.0088; 1024 tokens 1.0421 ± 0.0049. No-swap ablation at 512 tokens: 1.0678 ± 0.0104.

## 2. Replacement for the "LoRA fine-tuning (running)" bullet

**LoRA fine-tuning (done at reduced scale).** Qwen2.5-0.5B with a zero-initialised 3-way classification head and LoRA (rank 16, alpha 32, all linear layers; 8.8M of 502.9M parameters, 1.75%), trained for one epoch (250 optimizer steps, effective batch 32, learning rate 1e-4) on a seeded 8,000-row subset of the training partition, then scored on all 11,496 validation rows in both A/B orders. Inputs are truncated symmetrically to a token budget (prompt at most 256 tokens, the rest shared between the responses). Because only a 4 GB laptop GPU was available, this is a scale-down of the proposal (a 1–2B model, QLoRA); QLoRA runs end to end in a smoke test but has no reported result.

## 3. Interpretation paragraph (add to Section 3)

The LoRA models learn a small amount of signal. The best configuration (1024 tokens) improves on the class prior by 0.055 log loss (5.0%), against 0.081 (7.4%) for gradient boosting. Swap augmentation lowered log loss by 0.0086 (95% interval 0.0064 to 0.0107, three seeds), and longer input helped in every seed (256 → 512 → 1024 tokens: 1.0778, 1.0592, 1.0421). Even so, no LoRA run beats the numeric-feature baselines (1.0158 for gradient boosting, 1.0351 for logistic regression); the 1024-token model does beat TF-IDF (1.0469), tuned MiniLM (1.0757) and the first DeBERTa-v3-xsmall run (1.0777), but not the reworked pairwise DeBERTa (1.0010 for the latest run, from Sumith's `deberta-pairwise` branch). The team's final model is that DeBERTa blended 0.5/0.5 with the stacked ensemble (0.9878, 51.1% accuracy), and adding LoRA to the blend received zero weight. The swap-averaged models still change their predicted class on 47–60% of pairs when A and B are exchanged, so position sensitivity remains. We cannot say whether the gap to the feature baselines closes at the proposed scale.

## 4. Updates to the "Incomplete" bullet and the plan table

* Remove from "Incomplete": "truncation-length ablation" and "multi-seed runs for the neural models" (done for the 0.5B LoRA model with 3 seeds). Keep: a QLoRA / 1–2B run on more than 10% of the data, the local-test score, the Kaggle submission, final calibration and error analysis on the final model, the final report and presentation.
* Plan table, row "Swap-averaged inference and truncation-length ablation" (Varshain): **Done** (0.5B, 3 seeds, lengths 256 / 512 / 1024).
* Plan table, row "Finish LoRA training; save validation predictions" (Varshain): **Done for 0.5B**; predictions are in `results/predictions/lora-qwen2.5-0.5b__*__validation.npz` in the standard format, so calibration and error-analysis scripts can pick them up. Avani's 1.5B QLoRA run (1.0658, 43.1%) is a separate result and is listed as its own row above.
* Answer for the TA question "Is a single-seed LoRA run acceptable?": the LoRA results use three seeds per configuration.

## 5. Notes to confirm with the team

1. Avani's Qwen2.5-1.5B QLoRA run finished (validation log loss 1.0658, accuracy 43.10%, about 5 h 54 min on Kaggle T4 GPUs; her `kaggle/lora/README.md`). It is her result, not mine, and it is one seed on 10% of the training rows. Her prediction and metrics files are not in the repository, so macro F1, ECE and calibration for it are not available; ask her to add them.
2. `CONTRIBUTIONS.md` lists my LoRA work as "Planned ... status: see final report". Suggested replacement for that clause: "LoRA fine-tuning pipeline (`src/llm_data.py`, `src/lora.py`, `scripts/run_lora.py`), swap augmentation and symmetric truncation, a 0.5B LoRA experiment grid with 3 seeds (swap-augmentation and truncation-length ablations), tests, and the seed-averaged summary with paired bootstrap intervals (`scripts/summarize_lora.py`, `reports/lora_section.md`)."
3. `FINISH_CHECKLIST.md` lists `finetune_lora.py --qlora` GPU runs. Avani ran the 10% pilot; the 25% main run and the truncation ablation for the large model have not been run.

## 6. Presentation slides for my part (about 2 minutes)

**Slide A. Fine-tuning a small LLM with LoRA**
* Qwen2.5-0.5B plus a 3-way head; LoRA rank 16 on all linear layers (1.75% of parameters trained).
* Zero-initialised head: training starts at the uniform prediction (log loss 1.0986) instead of 2.9.
* Swap augmentation: random A/B order in training, both orders averaged at inference.
* Symmetric truncation: prompt at most 256 tokens, responses share the rest.
* Scale-down (4 GB laptop GPU): 8,000 training rows, one epoch, full validation set.

**Slide B. Results (3 seeds, validation log loss)**
* Chart: 256 tokens 1.0778, 512 tokens 1.0592, 1024 tokens 1.0421, plain 512 tokens 1.0678, against the prior 1.0972 and gradient boosting 1.0158.
* Swap augmentation: gain 0.0086, interval excludes zero. Longer input helped in every seed.

**Slide C. Honest takeaway**
* LoRA at this scale learns some signal and beats TF-IDF, MiniLM and the first DeBERTa run, but not the numeric-feature baselines or the reworked pairwise DeBERTa, and it gets zero weight in the final blend.
* Position sensitivity remains (flip rate 0.47–0.60).
* Avani's 1.5B QLoRA run (10% of the data, one seed): 1.0658, 43.1%, about the same as my 0.5B model. Next: QLoRA / 1–2B on more data and more seeds.

Speaker note: say clearly that the gap to the baselines may reflect the reduced scale, which we did not test.
