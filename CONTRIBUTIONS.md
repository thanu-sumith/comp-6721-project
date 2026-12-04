# Team contribution statement

> **Draft: each member must confirm or edit their own line before submission.** It follows the
> division of work in the Week 3 proposal and the files in this repository; it must reflect the
> work actually done.

| Member | Student ID | Main contributions |
|---|---|---|
| Varshain Gopichandar Sreedevi | 40352125 | Setup, data parsing and EDA (class balance, lengths, position bias), prompt-grouped split and leakage audit (`src/baseline.py`, notebook, Lab 04 evidence script). LoRA fine-tuning pipeline (`src/llm_data.py`, `src/lora.py`, `scripts/run_lora.py`), swap augmentation and symmetric truncation, a 0.5B LoRA experiment grid with 3 seeds (swap-augmentation and truncation-length ablations), tests, and the seed-averaged summary with paired bootstrap intervals (`scripts/summarize_lora.py`, `reports/lora_section.md`). |
| Thanugundla Sumith Reddy | 40350566 | Frozen sentence-embedding experiment (MiniLM chunk-mean) and its tuned version (`reports/embedding_tuning.md`); first DeBERTa fine-tuning and answer-order audit; order-symmetric DeBERTa (`src/pairwise_deberta.py`, `scripts/train_pairwise_deberta.py`, tests), two seeds and a text-only ablation (Mac and Kaggle GPUs), cross-fitted blending with the stacked ensemble (`scripts/crossfit_blend.py`), behaviour and slice analyses (`scripts/behaviour_tests.py`, `scripts/analyze_pairwise_deberta.py`, `reports/deberta_pairwise.md`, `reports/deberta_behaviour_keynote.md`). Shared baseline work in Week 5. |
| Avani Dipakbhai Gajjar | 40345876 | Prior, numeric-feature and TF-IDF baselines, swap augmentation, train-only selection, log-loss/ECE/calibration code, temperature scaling, E1 bias analysis, E3 data efficiency and label-noise audit, error analysis, submission script (`src/metrics.py`, `features.py`, `models.py`, `calibration.py`, `selection.py`, `scripts/*`, `reports/avani_*.md`). |

Contact person for administrative communication: _(fill in)_.
Shared by all: final report, presentation, Kaggle late submission.
