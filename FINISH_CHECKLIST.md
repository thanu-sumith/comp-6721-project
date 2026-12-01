# Finish checklist (tick every box before submitting)

## Experiments
- [ ] `bash scripts/run_remaining.sh` (truncation ablation, calibration, risk-coverage, tables)
- [ ] **GPU, in this order** (do `--dry-run 64` first to time it; timings are NOT measured):
  - [ ] `finetune_lora.py --qlora --train-fraction 0.1 --max-len 512 --epochs 1` (pilot)
  - [ ] `finetune_lora.py --qlora --train-fraction 0.25 --max-len 768 --epochs 1` (main)
  - [ ] truncation ablation for the neural model: same command with `--max-len 256`/`1024` and `--tag len256`/`len1024`
  - [ ] cascade: `python scripts/run_cascade.py --cheap numeric_hgb__swapaug --strong lora__qlora`
- [ ] Embedding classifiers: `python scripts/run_embeddings.py --classifier mlp` and `--classifier lgbm` (proposal: LR / LightGBM / small MLP)
- [ ] DeBERTa: validation probabilities ingested with `scripts/ingest_predictions.py`, settings written down
- [ ] Final model chosen from VALIDATION results only
- [ ] `python scripts/run_local_test.py ...` run ONCE for that model
- [ ] Kaggle: `make_submission.py` (numeric/TF-IDF) or `--kaggle-test` + `submission_from_probs.py` (neural); upload once

## Report (every ⟦TO FILL⟧ gone)
- [ ] Truncation table, local-test result, Kaggle score, DeBERTa row and method paragraph, GPU type
- [ ] Figures inserted from `results/figures/`
- [ ] Contribution table confirmed by all three members
- [ ] Exported to Word or PDF and also saved as `reports/final_report.md`

## Repository
- [ ] Sumith's `scripts/tune_embeddings.py`, encoding script and tests committed
- [ ] Meaningful commits from all three members (the grader looks at history)
- [ ] README run order works from a fresh clone; no data or keys committed

## Presentation
- [ ] DeBERTa row on the results slide filled or removed
- [ ] Everyone speaks; rehearse to the announced time
