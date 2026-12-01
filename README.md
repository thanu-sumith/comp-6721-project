# COMP 6721 Project — NLP-3

Predict human preferences between two chatbot responses: **A wins**, **B wins**, or **tie**. Inputs are the prompt and both responses. The primary metric is multiclass log loss; secondary metrics are accuracy and macro F1.

## Start here

Run these commands from this repository folder. Use a separate virtual environment for this project (Python 3.11+ recommended).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Download `train.csv` yourself from the [LLM Classification Finetuning competition](https://www.kaggle.com/competitions/llm-classification-finetuning/data), after accepting its access terms, and put it in `data/raw/train.csv`. Do not commit the dataset or Kaggle credentials.

Open `notebooks/01_data_exploration.ipynb` and run its cells in order. It inspects the data, saves fixed prompt-grouped split IDs, and evaluates a class-prior baseline on validation data. It stops with a helpful message if the dataset is missing. Data exploration and the class-prior validation baseline have been completed. See [the first-draft report](reports/first_draft_report.md) for measured findings and the remaining response-overlap review.

## Files

- `notebooks/01_data_exploration.ipynb`: exploration, split creation, validation baseline.
- `src/baseline.py`: reusable parsing, checks, grouped split, and baseline code.
- `data/raw/`: local downloaded data; ignored by Git.
- `data/splits/`: fixed row-ID assignments and data fingerprint; ignored by Git. Share these files privately with teammates so every model uses exactly the same split.
- `results/figures/`: saved charts.
- `results/metrics/`: validation scores and package versions.
- `reports/project_plan.md`: concise Task 8 experiment plan.
- `reports/first_draft_report.md`: initial report with pending results clearly marked.

Alternatively, run the starter from the terminal:

```bash
python -m src.baseline
```

## Baselines, calibration and data-efficiency (Avani's tasks)

Run from the repo root after `data/raw/train.csv` and the team's shared `data/splits/` files are in place:

```bash
python tests/smoke_test.py                 # optional: checks the code runs (synthetic data only)
python scripts/run_baselines.py            # prior, numeric LR / gradient boosting, TF-IDF LR (validation only)
python scripts/run_calibration.py          # temperature scaling, ECE, reliability diagrams
python scripts/run_data_efficiency.py      # E3: learning curves + label-noise audit
```

Code lives in `src/metrics.py`, `src/features.py`, `src/models.py`, `src/calibration.py`, `src/experiment.py`. Every model saves validation probabilities to `results/predictions/<model>__<variant>__seed<k>__validation.npz`; any later model (embeddings, DeBERTa, LoRA) that saves the same format is picked up by `run_calibration.py` automatically. None of these scripts score the local test partition.

## LoRA / QLoRA fine-tuning (Varshain's tasks)

Needs a CUDA GPU (Kaggle / Colab recommended) and the extra packages. Same data and split files as above.

```bash
python -m pip install -r requirements.txt -r requirements-llm.txt
python tests/test_llm.py                                    # offline logic tests (tiny random model, CPU)
python scripts/run_lora.py --stats-only --max-len 512 1024 2048   # truncation statistics only, no GPU
python scripts/run_lora.py --model Qwen/Qwen2.5-0.5B --max-len 512 --max-train 2000 --max-val 1000   # smoke run
python scripts/run_lora.py --model Qwen/Qwen2.5-1.5B --load-4bit --max-len 1024 --seed 42           # QLoRA run
python scripts/run_lora.py --max-len 512 1024 2048 --no-swap-aug   # truncation ablation, no swap augmentation
```

- `--swap-aug` (default) trains on random A/B orders with swapped labels and averages both orders at inference; `--no-swap-aug` is the plain variant.
- Code: `src/llm_data.py` (tokenisation, truncation budget, A/B swap), `src/lora.py` (model, training loop, prediction). The script trains on the train partition and scores validation only; the local test partition is never touched.
- Outputs: `results/predictions/lora-<model>__<swapaug|plain>-len<L>__seed<k>__validation.npz` (same format as the baselines, plus `probs_ab` / `probs_ba` for the position-bias analysis, so `run_calibration.py` picks them up) and `results/metrics/lora-<model>__<variant>__seed<k>.json`. Adapters are saved under `data/cache/lora/` (Git-ignored).
- The classification head starts at zero, so training begins at log loss = ln 3 (a randomly initialised head gave a starting loss of ~2.9 in a smoke run).
- Tokenised data is cached in `data/cache/lora_tokens/` (Git-ignored). The cache is built by a separate process and is keyed by tokenizer, dataset hash, split hash and the data options; pass `--refresh-cache` to rebuild it.
- The script sets `OPENBLAS_NUM_THREADS=1` before importing numpy/scipy. On a RAM-limited Windows laptop, scipy's per-thread buffers otherwise made the GPU model load fail with a spurious "CUDA out of memory". Training runs on the GPU, so this costs nothing meaningful.
- Use the dependency pair in `requirements-llm.txt` (peft 0.10 with transformers 4.38). peft 0.21 needs a much newer transformers and fails to import with 4.38.
- Several seeds (the proposal reports averages over seeds), for example in bash: `for s in 42 43 44; do python scripts/run_lora.py --max-len 1024 --seed $s; done`. Each seed writes its own prediction and metrics files.
- On Kaggle / Colab: enable a GPU, clone the repo, upload `train.csv` to `data/raw/` and the two split files to `data/splits/` (private upload, never committed), then run the commands above.
- Status: the scaled-down grid is done (Qwen2.5-0.5B, LoRA bf16, 8,000 training rows, 1 epoch, full validation, both A/B orders). Validation log loss, mean ± sd over 3 seeds: swap-aug 512 tokens 1.0592 ± 0.0088, plain 512 tokens 1.0678 ± 0.0104 (class prior 1.0972); single-seed length ablation: 256 → 1.0806, 1024 → 1.0385. These do not beat the team's best classical baseline (about 1.016). No QLoRA or 1.5B result at scale. Details: `reports/lora_results.md`, `reports/lora_section.md`.

## Evaluation rules

Label order: `0 = A wins`, `1 = B wins`, `2 = tie`. There is no single positive class in this multiclass task. Group by parsed prompt; never let a prompt cross partitions. Fit features, class priors, and models on training data only. Tune and calibrate using validation data (use a separate calibration subset or nested procedure for later calibration comparisons). Reserve the local test partition for final evaluation. Hidden Kaggle labels cannot support local metrics.

Use seed 42 for the initial saved split; keep that split fixed for model comparisons. Later repeat training with several seeds and report variability. Never overwrite split files silently. Prompt grouping addresses repeated prompts; additional source or duplicate-response leakage must still be audited before final reporting.

## Next milestones

1. Review the completed data audit, including empty responses and cross-partition response pairs.
2. Agree on the split policy and privately share the exact saved assignments.
3. Preserve the measured class-prior validation baseline; rerun it if the split changes.
4. Add numerical-feature and TF-IDF logistic-regression baselines using the same IDs.
5. Study embeddings, fine-tuning, calibration, and bias according to the proposal and available compute.

## Team and source

Varshain Gopichandar Sreedevi; Thanugundla Sumith Reddy; Avani Dipakbhai Gajjar.

Scope and responsibilities follow the supplied Week 3 revised NLP-3 proposal. This repository does not establish instructor approval or completed experiments. The dataset is not redistributed.
