# Embedding classifier tuning — November 30, 2026

The second embedding experiment reused every frozen MiniLM vector from the first
run and selected logistic-regression regularization using training-only grouped
cross-validation. No text was re-encoded. The original fixed-C experiment remains
unchanged. The local test partition was neither encoded nor scored.

## Selection protocol

- Original v1 dataset and saved split hashes were required to match.
- 131,525 unique cached vectors were read in read-only mode, covering the
  137,949 prompt/response fields of train plus validation.
- Feature construction stayed fixed at 2,307 features. The encoder stayed frozen;
  no swap augmentation or feature ablation was added.
- The C grid was fixed before the run: 0.001, 0.01, 0.1, 1.0.
- Every candidate used the same three `StratifiedGroupKFold` folds inside the
  34,487-row training partition, grouped by parsed prompt, with seed 42.
- A fresh StandardScaler and logistic-regression classifier were fitted on each
  fold's fitting rows only. Held-out fold rows did not enter scaling or fitting.
- Mean fold log loss selected C. Validation scores and calibration did not select C.
- The selected classifier was then fitted on all training rows and evaluated on
  the full 11,496-row validation partition.

| C | Mean training-CV log loss |
|---:|---:|
| **0.001** | **1.097804** |
| 0.01 | 1.148724 |
| 0.1 | 1.169422 |
| 1.0 | 1.172805 |

C=0.001 was the best of the tested values, not an established global optimum.
The final classifier converged in 53 iterations. The run completed in about
65 seconds on CPU, including cache loading, 12 CV fits and one final fit.
Training-CV scores use smaller fitting subsets and are distinct from the final
shared validation scores below.

## Validation comparison

| Metric | Original fixed C=1 | Tuned C=0.001 |
|---|---:|---:|
| Accuracy | 43.0672% | **43.7196%** |
| Macro F1 | 0.428520 | **0.434876** |
| Raw log loss (lower is better) | 1.106242 | **1.075742** |
| Cross-fitted calibrated log loss | 1.063222 | **1.060152** |
| Raw top-label ECE (15 bins) | 0.102334 | **0.059603** |
| Calibrated top-label ECE (15 bins) | 0.010378 | **0.009630** |

The class-prior reference is log loss 1.097224 and accuracy 34.9078%. Tuning now
beats that reference even before calibration. The calibrated improvement over
the original embedding model is modest; no statistical significance is claimed.
The raw tuned log-loss prompt-group bootstrap interval is [1.066663, 1.084428];
it is not an interval for the calibrated model or for the improvement difference.

The team's numerical gradient-boosting baseline remains stronger: its published
swap-augmented result is approximately 48.48% accuracy and 1.01584 raw log loss.
Regularization tuning improves this particular embedding pipeline but does not
establish superiority over the team's inexpensive baselines.

## Calibration

The unchanged team script was run against the separate tuning directory. It
fits a temperature on one prompt-grouped validation fold and evaluates the
other, then reverses roles. Positive scalar temperature scaling preserves the
most likely class, so accuracy and F1 remain unchanged. The full-validation
temperature retained for a future final evaluation is 1.682112; the reported
validation score uses cross-fitted temperatures instead.

## Verification and limitations

All nine focused software tests passed. Tests cover cache immutability and
missing-cache failures, actual fold-only scaler inputs, search validation, plus
the six original embedding tests. Post-run checks verify complete aligned
validation IDs/labels, normalized probabilities, independently recomputed raw
and calibration metrics, group separation in every CV fold, correct C selection,
a scaler fitted on exactly 34,487 rows, and matching predictions after classifier
reload. Original split files, cache, model, predictions and metrics retain their
pre-experiment hashes.

The known 27 v1 response-pair groups spanning partitions remain a limitation.
Validation has also been examined in earlier development comparisons. These are
development results, not a final local-test or Kaggle score. There is one training
seed and one CV partitioning seed; this is not a multi-seed robustness study.
No further C values were tried after inspecting validation results.

## Files and reproduction

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/tune_embeddings.py
python scripts/run_calibration.py --results results/embedding_tuning --pattern 'embeddings__*__validation.npz'
```

Existing experiment directories are not overwritten. For another run, pass a
fresh `--results` directory to both commands. The original encoder configuration,
embedding cache, train.csv and exact saved v1 split files are required. No encoder
download or GPU is needed for this experiment.

- `results/embedding_tuning/metrics/selection.json`: CV scores and provenance.
- `results/embedding_tuning/metrics/embeddings_minilm_chunkmean_tuned_validation.json`:
  raw validation metrics, original comparison and source/environment details.
- `results/embedding_tuning/metrics/calibration_study.json`: calibration metrics.
- `results/embedding_tuning/metrics/verification.json`: artifact and protocol checks.
- `results/embedding_tuning/predictions/embeddings__minilm_chunkmean_tuned__seed42__validation.npz`:
  probabilities for Avani, with aligned IDs and labels (share privately).
- `results/embedding_tuning/models/embeddings__minilm_chunkmean_tuned__seed42.joblib`:
  fitted classifier, encoder configuration and selection details (local only).
