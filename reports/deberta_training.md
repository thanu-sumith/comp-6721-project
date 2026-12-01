# DeBERTa-v3-xsmall training — November 30, 2026

The first full DeBERTa experiment completed 2,156 optimizer updates and scored
all 11,496 examples in the shared validation partition.

| Validation configuration | Accuracy | Log loss | Macro F1 | B-win recall |
|---|---:|---:|---:|---:|
| Original order | 39.34% | 1.07765 | 0.3077 | 0.00% |
| Averaged across both orders | 42.50% | 1.07770 | 0.4248 | 43.17% |

The saved model selected the first answer about 72% of the time in either order.
After mapping predictions back to the original A/B labels, 73.17% of top
predictions changed. The cross-fitted calibrated log loss for the original
order was 1.07648. See [validation results](../results/deberta_v3_xsmall/metrics/validation.json)
and the [answer-order check](../results/deberta_v3_xsmall/metrics/answer_order.json).

## Protocol

- Pinned model: `microsoft/deberta-v3-xsmall`, revision
  `4b419818330868dff6a60ad3e6b1c730f8b8c0c6`.
- Fine-tune all encoder weights and a new three-class classification head.
- Label order: A wins (0), B wins (1), tie (2).
- Reuse the exact v1 split: 34,487 training rows and 11,496 validation rows.
  The 11,494-row local test partition is not tokenized or scored.
- Fixed two-epoch budget, seed 42; no validation-based epoch or hyperparameter
  selection. Validation is scored once after the training budget finishes.
- AdamW, learning rate 0.00002, weight decay 0.01, linear warmup/decay with 10%
  warmup, gradient norm clipped at 1.0.
- Microbatch 8, gradient accumulation 4, effective batch 32. The final incomplete
  accumulation group is normalized by its actual number of examples.
- Explicit float32 model weights on the Mac GPU. The pretrained checkpoint stores
  float16 tensors; relying on automatic dtype loading caused non-finite loss
  after an optimizer update in the first pilot. Full precision passed the real
  pilot and is enforced and regression-tested.

## Inputs and truncation

The input is `[CLS] prompt [SEP] answer A [SEP] answer B [SEP]`, padded to 256
tokens. Prompt content is capped at 64 tokens. The remaining budget is shared
between answers; a short answer donates unused budget to the other. Truncated
segments retain their beginning and end. Both nonempty answers retain a share
even when the prompt is long. This is a fixed policy for the first experiment,
not a truncation-length ablation. Token-loss statistics are recorded in the final
report. Multi-turn text uses the project's existing joined-text representation.

## Preflight evidence

Fourteen focused software tests passed. They include balanced input budgets,
empty segments, label alignment, float32 conversion, optimizer/checkpoint reload,
plus the existing embedding and tuning tests. A real pilot used 64 training rows,
16 validation rows and two optimizer updates. Both encoder and classifier weights
changed, validation probabilities were exported, and the GPU checkpoint reloaded
on CPU with the safe weights-only loader. Pilot scores are not project results.

## Progress and artifacts

- `results/deberta_v3_xsmall/run_config.json`: immutable run settings, dataset and
  split fingerprints, model revision, source hashes and environment versions.
- `results/deberta_v3_xsmall/status.json`: live training or evaluation progress.
- `results/deberta_v3_xsmall/checkpoints/last.pt`: resumable model, optimizer,
  scheduler and RNG state; saved early at update 10, every 100 updates, at epoch
  boundaries and at the end. Local only.
- `results/deberta_v3_xsmall/model/`: final model/tokenizer, written after training.
- `results/deberta_v3_xsmall/metrics/validation.json`: final measured results,
  written after training and full validation evaluation.
- `results/deberta_v3_xsmall/predictions/deberta__v3xsmall_len256__seed42__validation.npz`:
  final aligned `ids`, `probs`, `y` for Avani. This file is written only after the
  run reaches evaluation. Predictions/checkpoints/model files are Git-ignored.

## Run and resume

```bash
python -m pip install -r requirements-deberta.txt
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/train_deberta.py --device mps --results results/reproduce_deberta
python scripts/check_deberta_swap.py --device mps --run results/reproduce_deberta
```

If interrupted after a checkpoint, resume the same run and settings:

```bash
python scripts/train_deberta.py --device mps --resume --local-files-only --results results/reproduce_deberta
```

The pinned model and token cache are retained under `data/cache/`. Resume checks
require the original configuration and source hashes, preventing accidental reuse
of a checkpoint with changed data or training settings. A new experiment uses a
fresh `--results` directory. GPU access is required for the MPS run; CPU and CUDA
are explicit alternatives for other machines.

After final validation predictions exist, use Avani's calibration script:

```bash
python scripts/run_calibration.py --results results/deberta_v3_xsmall --pattern 'deberta__*__validation.npz'
```

## Limits

This first run uses one seed and fixed settings. The known v1 response-pair
overlap remains documented. The model's long inputs are truncated, unlike the
earlier chunk-averaged embedding method. No accuracy or log-loss improvement is
assumed before measurement. Compare raw and calibrated results with the published
numerical/TF-IDF baselines and both embedding experiments. A final local test or
Kaggle submission is a separate later decision.

[Official model card](https://huggingface.co/microsoft/deberta-v3-xsmall)
