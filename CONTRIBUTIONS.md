# Team contribution statement

> **Draft: each member must confirm or edit their own line before submission.** It follows the
> division of work in the Week 3 proposal and the files in this repository; it must reflect the
> work actually done.

| Member | Student ID | Main contributions |
|---|---|---|
| Varshain Gopichandar Sreedevi | 40352125 | Setup, data parsing and EDA (class balance, lengths, position bias), prompt-grouped split and leakage audit (`src/baseline.py`, notebook, Lab 04 evidence script). Planned: LoRA/QLoRA and truncation work (status: see final report). |
| Thanugundla Sumith Reddy | 40350566 | Frozen sentence-embedding experiment (MiniLM chunk-mean) and its tuned version (`reports/embedding_tuning.md`); first DeBERTa fine-tuning and answer-order audit; order-symmetric DeBERTa (`src/pairwise_deberta.py`, `scripts/train_pairwise_deberta.py`, tests), latest model fine-tuned on a Kaggle GPU, with a repeat run and a text-only check, cross-fitted blending with the stacked ensemble (`scripts/crossfit_blend.py`), behaviour and slice analyses (`scripts/behaviour_tests.py`, `scripts/analyze_pairwise_deberta.py`, `reports/deberta_pairwise.md`, `reports/deberta_behaviour_keynote.md`). Shared baseline work in Week 5. |
| Avani Dipakbhai Gajjar | 40345876 | Prior, numeric-feature (logistic regression, gradient boosting) and TF-IDF baselines; swap augmentation and swap averaging; train-only hyperparameter selection; log-loss, ECE and temperature-scaling calibration code and study; E1 bias and shortcut analysis (length, position, author style); E3 data-efficiency learning curves and label-noise audit (out-of-fold flagging, cleaning retrain, blind manual review); duplicate response-pair audit (strict vs response-text definitions, cross-partition overlap, 49-row test sensitivity set); TF-IDF truncation ablation; error analysis for baselines, LoRA and tuned embeddings; report-generation scripts (`src/metrics.py`, `features.py`, `models.py`, `calibration.py`, `selection.py`, `scripts/run_*.py`, `scripts/fill_avani_report.py`, `scripts/make_noise_review_sheet.py`, `reports/avani_*.md`). |

Contact person for administrative communication: _(fill in)_.
Shared by all: final report, presentation, Kaggle late submission.
