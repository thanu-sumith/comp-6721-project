# COMP 6721 Project — NLP-3

Predict human preferences between two chatbot responses: **A wins**, **B wins**, or **tie**. Inputs are the prompt and both responses. The primary metric is multiclass log loss; secondary metrics are accuracy and macro F1.

## Final results

The final model averages the **latest order-symmetric DeBERTa and stacked feature ensemble** with fixed **0.5/0.5** weights. The held-out score uses temperature **0.9452**, fitted on validation.

| Evaluation | Rows | Log loss ↓ | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Cross-fitted validation | 11,496 | 0.9878 | 51.12% | 0.5018 |
| Held-out local test (scored once) | 11,494 | 0.9958 [95% CI 0.9867, 1.0045] | 50.14% | 0.4928 |
| Test sensitivity check, excluding 49 response-text overlaps | 11,445 | 0.9975 | 50.05% | — |

Held-out F1 for A / B / tie was **0.538 / 0.537 / 0.403**. The first DeBERTa reached **1.0777 log loss and 39.34% accuracy** on validation. The latest DeBERTa alone reached **1.0010 and 50.32%**.

[Final report (Markdown)](reports/final_report.md) · [Final report (PDF)](reports/final_report.pdf) · [Saved held-out results](results/metrics/local_test_final_blend.json)

## Reproduce everything (run from the repository root)

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

1. Download `train.csv` from the [LLM Classification Finetuning competition](https://www.kaggle.com/competitions/llm-classification-finetuning/data) (accept the terms) into `data/raw/train.csv`. The dataset is never committed.
2. Create the fixed split (seed 42, prompt-grouped, ~60/20/20). It is written to `data/splits/` (git-ignored). **Teammates must use identical files**; share them privately, or regenerate with the same data and library versions:
   ```bash
   python -m src.baseline
   ```
3. Run the experiments in this order (each writes to `results/`; none of them score the local test partition):

| Step | Command | What it produces |
|---|---|---|
| 0 | `python tests/smoke_test.py` | Synthetic-data check that every script runs (numbers are meaningless) |
| 1 | `python scripts/run_baselines.py` | Class prior, numeric LR / gradient boosting, TF-IDF LR; plain and swap-augmented; 3 seeds; C chosen by train-only grouped CV |
| 2 | `python scripts/tune_embeddings.py --results results/reproduce_embedding_tuning` | Tuned frozen MiniLM + LR using the original embedding cache and train-only grouped CV. See [embedding tuning](reports/embedding_tuning.md). |
| 3 | `python scripts/train_deberta.py --device mps --results results/reproduce_deberta` | Full DeBERTa-v3-xsmall fine-tuning and aligned validation probabilities. See [the experiment report](reports/deberta_training.md) for the answer-order check and calibration. |
| 3b | `python scripts/finetune_lora.py --qlora --train-fraction 0.25` (GPU) | LoRA/QLoRA on Qwen2.5-1.5B with a 3-way head, swap augmentation; writes validation probabilities in the standard format |
| 3c | Truncation ablation for the neural models: repeat 3/3b with `--max-len 256`, `512`, `1024` and `--tag len256` etc. | Truncation-length ablation (TF-IDF version is step 7) |
| 4 | `python scripts/run_calibration.py` | Temperature scaling, ECE, reliability diagrams for every saved prediction file |
| 5 | `python scripts/run_bias_analysis.py` | E1: length, position (A/B flip) and author-style analysis |
| 6 | `python scripts/run_data_efficiency.py` | E3: learning curves and label-noise audit |
| 7 | `python scripts/run_truncation_ablation.py` | Truncation-length ablation (TF-IDF) |
| 8 | `python scripts/run_error_analysis.py` | Confusion, slices, tie recall, high-confidence errors |
| 9 | `python scripts/run_risk_coverage.py` then `python scripts/run_cascade.py --cheap numeric_hgb__swapaug --strong lora__qlora` | E2: abstention curves, and a cascade that routes low-confidence pairs from the cheap model to the LoRA model (with a random-routing control) |
| 10 | `python scripts/summarize_results.py` | Writes `reports/results_table.md` |
| 11 (once, at the very end) | `python scripts/run_local_test.py --model numeric_hgb --variant swapaug --temperature <T from calibration_study.json>` | One-shot local-test score; refuses to run twice |
| 12 | `python scripts/make_submission.py --model numeric_hgb --variant swapaug` (needs `data/raw/test.csv`), **or** for a neural model run it with `--kaggle-test data/raw/test.csv` then `python scripts/submission_from_probs.py results/predictions/<name>__kaggle_test.npz` | `submission.csv` for the single late Kaggle submission |

Seeds: 42, 43, 44 (split seed 42). Environment used for the reported numbers: Python 3.11.4, NumPy 2.4.6, pandas 3.0.6, scikit-learn 1.9.1, Matplotlib 3.11.2 (`results/metrics/versions.json`).

## Layout

- `src/`: parsing and split (`baseline.py`), features, models, metrics, calibration, train-only selection.
- `scripts/`: one script per experiment (table above). `tests/smoke_test.py`: synthetic end-to-end check.
- `results/metrics`, `results/figures`, `results/error_analysis`: committed outputs behind every number in the report. `results/predictions/` (probabilities) is git-ignored and regenerated by the scripts.
- `reports/`: `final_report.md` (final technical report), `results_table.md` (auto-generated), `avani_methods.md` / `avani_results.md` (detailed baselines, calibration, E1, E3 write-up), `project_plan.md`. `first_draft_report.md` and `lab04_project_report.md` are earlier snapshots, superseded by the final report.
- `CONTRIBUTIONS.md`: team contribution statement.

## Frozen embedding experiment (Sumith)

The first real-data run is complete. Validation accuracy is **43.0672%** versus
34.9078% for the class prior. Raw log loss is 1.106242 (worse than the prior's
1.097224); the team's cross-fitted calibration improves it to **1.063222**.
See [the experiment report](reports/embedding_experiment.md) for results, checks,
reproduction and the unresolved v1 response-overlap limitation. DeBERTa is not
implemented by this experiment; final local test performance remains unmeasured.

The first embedding model uses the pinned `all-MiniLM-L6-v2` encoder with a
training-only `StandardScaler` and multinomial logistic regression. Encoder
weights stay frozen. It requires the team's existing split files; it will not
create replacement assignments. Only train and validation text is encoded.

```bash
python -m pip install -r requirements-embeddings.txt
python -m unittest discover -s tests -p test_embeddings.py -v
python scripts/run_embeddings_original.py
```

`--device mps` selects Apple GPU acceleration; `--device cpu` runs on CPU.
The encoder's default revision is pinned in `src/embeddings.py`. Model downloads
and resumable document embeddings are cached under the ignored `data/cache/`.
`--local-files-only` supports a pre-populated local model cache.

Long text is split into consecutive chunks of at most 254 content tokens plus
special tokens. Normalized chunk embeddings are averaged by content-token count,
then normalized again. No content tokens are deliberately truncated. Empty text
maps to a zero vector. Features combine prompt/A/B embeddings, absolute A/B
differences, prompt-answer products, and three cosine similarities. With the
384-dimensional encoder this gives 2,307 classifier features. This pooling loses
cross-chunk interactions and explicit conversation-turn alignment.

The initial classifier uses fixed C=1 and seed 42; there is no validation grid
search. Optional `--swap-aug` trains both orderings and averages swapped
probabilities. Any scaler is fitted on training rows only. Reports include
dataset and split hashes, model revision, environment versions, token coverage,
class-prior comparison, and a prompt-group bootstrap log-loss interval. The
interval does not measure training-seed variability. Current v1 response-pair
overlap remains a limitation. The local test partition is not encoded or scored.

Outputs:

- `results/metrics/embeddings_minilm_chunkmean_validation.json`: measured scores and provenance.
- `results/predictions/embeddings__minilm_chunkmean__seed42__validation.npz`: complete aligned validation `ids`, `probs`, `y` in A/B/tie order.
- `results/models/embeddings__minilm_chunkmean__seed42.joblib`: classifier and encoder configuration (local only).
- `results/figures/embeddings_minilm_chunkmean_reliability.png`: validation reliability plot.

Prediction files are Git-ignored because their IDs reveal validation membership.
Share the prediction file privately with Avani, then run
`python scripts/run_calibration.py --pattern 'embeddings__*__validation.npz'`.
Each report lists whether log loss improved; improvement is not assumed.
Use a fresh `--results` directory to preserve a previous experiment rather than
overwriting its predictions.

## Embedding classifier tuning

The first training-only tuning run selected **C=0.001**. Validation accuracy is
**43.7196%**, raw log loss is **1.075742**, and cross-fitted calibrated log loss is
**1.060152**. See [the tuning report](reports/embedding_tuning.md) for comparison
with the original experiment, CV scores and limitations. The team's numerical
baseline remains stronger than tuned MiniLM on validation.

The tuning experiment reuses the original document cache in read-only mode. It
does not load MiniLM, download weights or encode new text. The original dataset,
split fingerprints and encoder configuration must match the first experiment.

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/tune_embeddings.py
python scripts/run_calibration.py --results results/embedding_tuning --pattern 'embeddings__*__validation.npz'
```

The fixed C grid is `[0.001, 0.01, 0.1, 1.0]`. Each candidate is evaluated on the
same three prompt-grouped folds inside training. A fresh StandardScaler is fitted
only on the fitting rows of each fold. Mean fold log loss selects C; validation
scores do not select hyperparameters. The chosen classifier is fitted on all
training rows and then evaluated on the shared validation partition. No swap
augmentation or feature changes are included in this experiment.

Outputs go under `results/embedding_tuning/`, separately from the original run:

- `metrics/selection.json`: candidate/fold scores, fold counts, configuration and provenance.
- `metrics/embeddings_minilm_chunkmean_tuned_validation.json`: final raw validation results.
- `predictions/embeddings__minilm_chunkmean_tuned__seed42__validation.npz`: aligned validation probabilities for Avani (Git-ignored).
- `models/`: fitted classifier and selection configuration (Git-ignored).

Existing experiment files are not overwritten; use a fresh `--results` directory
for another run. The final local test partition is neither encoded nor scored.

## DeBERTa training

DeBERTa-v3-xsmall completed two epochs of full fine-tuning on the v1 split.
Validation accuracy was **39.34%** with **1.07765** log loss. Averaging both answer
orders raised accuracy to **42.50%** with **1.07770** log loss. The run uses a
balanced 256-token prompt/A/B budget and float32 training.

```bash
python -m pip install -r requirements-deberta.txt
python scripts/train_deberta.py --device mps --results results/reproduce_deberta
python scripts/check_deberta_swap.py --device mps --run results/reproduce_deberta
```

See [the experiment report](reports/deberta_training.md) for results, preflight
checks, checkpoint recovery and output formats. These original runs report validation performance.

## Order-symmetric DeBERTa (Sumith)

The redesigned DeBERTa reads `prompt + answer A` and `prompt + answer B` through one
shared encoder (512 tokens per side) and compares them with a head that is exactly
symmetric in A and B, so it cannot prefer an answer because of its position.

| Model | Log loss | Calibrated | Accuracy |
|---|---:|---:|---:|
| First DeBERTa | 1.0777 | 1.0765 | 39.34% |
| **Latest DeBERTa (order-symmetric)** | **1.0010** | **0.9983** | **50.32%** |
| **Final model:** latest DeBERTa + stacked feature ensemble, fixed 0.5/0.5 | — | 0.9878 | 51.12% |
| **Final model on the held-out local test (scored once)** | — | **0.9958** | **50.14%** |

Tests on the first model (position bias, swap audit) led to the latest design. The latest model was
checked with a repeat run (seed 42, Mac: 1.0049) and a text-only run (1.0066); their results are in
`results/deberta_checks/`, and all behaviour-test results are in `results/behaviour_tests/`.

```bash
python -m unittest tests/test_pairwise_deberta.py -v
python scripts/train_pairwise_deberta.py --device cuda --fp16 --batch-size 4 --accumulation 4 --seed 43 --results results/deberta_pairwise   # ~55 min on a T4 (~8 h on an M1 Pro with --device mps)
python scripts/crossfit_blend.py
python scripts/analyze_pairwise_deberta.py
python scripts/behaviour_tests.py --run results/deberta_pairwise --tag deberta_pairwise --rows 11496 --device cuda
```

The Kaggle runs use `kaggle/` (see `kaggle/README.md`). Details:
[report](reports/deberta_pairwise.md) and [behaviour keynote](reports/deberta_behaviour_keynote.md).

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
- Status: the scaled-down grid is done (Qwen2.5-0.5B, LoRA bf16, 8,000 training rows, 1 epoch, full validation, both A/B orders, 3 seeds per configuration). Validation log loss, mean ± sd: swap-aug 256 tokens 1.0778 ± 0.0029, 512 tokens 1.0592 ± 0.0088, 1024 tokens 1.0421 ± 0.0049; plain (no swap aug) 512 tokens 1.0678 ± 0.0104 (class prior 1.0972). These do not beat the team's best classical baseline (about 1.016). Avani's single QLoRA run of Qwen2.5-1.5B on Kaggle (3,462 training rows, 512 tokens, one seed) scored 1.0658 validation log loss and 43.1% accuracy (`kaggle/lora/README.md`); I did not run QLoRA at scale myself. Details: `reports/lora_results.md`, `reports/lora_section.md`.

## Evaluation rules

Label order: `0 = A wins`, `1 = B wins`, `2 = tie`. Group by parsed prompt; a prompt never crosses partitions. Features, priors and models are fit on train only; hyperparameters are selected by prompt-grouped CV inside train; temperature scaling is fit on validation only (cross-fitted for reporting). The local test partition is scored once, at the end, by `run_local_test.py`. Hidden Kaggle labels are scored only by Kaggle (single late submission). Known limitation: 39 prompt/response pairs repeat, 6 with conflicting labels; no identical example crosses a partition because splits are prompt-grouped. 27 groups share response text across partitions (boilerplate replies under different prompts), touching 196 rows (94 train, 53 validation, 49 test); the held-out score is reported with and without the 49 test-side rows.

## Avani's experiments (baselines, calibration, bias, data efficiency, error analysis)

Prerequisites: `data/raw/train.csv` and `data/splits/` in place (see Setup above).
Run from the repo root, in this order:

```bash
python scripts/run_baselines.py              # prior, numeric LR/HGB, TF-IDF LR (train-only C selection)
python scripts/run_truncation_ablation.py    # TF-IDF at 500 / 1k / 2.5k / 5k / 10k characters
python scripts/run_calibration.py            # temperature scaling, ECE, reliability diagrams
python scripts/run_bias_analysis.py          # E1: length, position (A/B swap) and author-style analysis
python scripts/run_data_efficiency.py        # E3: learning curves (10/25/50/100 %) and label-noise retraining
python scripts/run_error_analysis.py --pattern "<prediction-file glob>"   # e.g. lora-*__validation.npz
python scripts/make_noise_review_sheet.py    # blind manual review sheet (fill reviewer columns, save as CSV UTF-8)
python scripts/fill_avani_report.py          # builds reports/avani_results.md from the result files
```

- Outputs: `results/metrics/` (JSON/CSV), `results/figures/`, `results/error_analysis/`.
- Report: `reports/avani_results.md` (generated from `reports/avani_results_template.md`) and `reports/avani_methods.md`.
- `scripts/merge_error_summary.py` merges per-run `error_analysis_summary.json` files.
- All numbers are on the validation partition; the local test partition is not used by these scripts.

## External resources

Data: Kaggle "LLM Classification Finetuning" (Chatbot Arena). Pretrained models: `sentence-transformers/all-MiniLM-L6-v2` (Reimers & Gurevych, 2019) and `microsoft/deberta-v3-small` (He et al., 2021) and `Qwen/Qwen2.5-1.5B` (Apache-2.0) with LoRA/QLoRA through `peft` and `bitsandbytes` (Hu et al., 2021; Dettmers et al., 2023), used through the Hugging Face libraries. Gradient boosting is scikit-learn `HistGradientBoostingClassifier` (not LightGBM).

## Team

Varshain Gopichandar Sreedevi (40352125); Thanugundla Sumith Reddy (40350566); Avani Dipakbhai Gajjar (40345876). See `CONTRIBUTIONS.md`.
