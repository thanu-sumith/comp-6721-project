#!/usr/bin/env bash
# The LoRA experiment grid, exactly as run for the report. Run from the repo root:
#   bash scripts/run_lora_experiments.sh
#
# Scaled to one 4 GB laptop GPU (RTX 3050): Qwen2.5-0.5B, LoRA in bf16, 8,000 training rows
# (a seeded subset of the 34,487-row train partition), ONE epoch, full 11,496-row validation
# set, both A/B orders scored. Hyperparameters are fixed in advance (not tuned on validation).
# Same effective batch (32 sequences) and learning rate in every run, so runs are comparable.
#
# Order = priority. A run is skipped when its validation predictions already exist, so the
# script can be stopped and restarted. Logs go to results/logs/ (not committed).
set -u
cd "$(dirname "$0")/.."
MODEL="Qwen/Qwen2.5-0.5B"
SHORT="lora-qwen2.5-0.5b"
NTRAIN=8000
mkdir -p results/logs

run() {  # run <variant> <seed> <max_len> [extra args...]
  variant="$1"; seed="$2"; L="$3"; shift 3
  tag="${variant}-len${L}"
  out="results/predictions/${SHORT}__${tag}__seed${seed}__validation.npz"
  if [ -f "$out" ]; then echo "skip   ${tag} seed ${seed} (exists)"; return; fi
  aug="--swap-aug"; [ "$variant" = "plain" ] && aug="--no-swap-aug"
  echo "$(date '+%H:%M:%S') start  ${tag} seed ${seed}"
  python scripts/run_lora.py --model "$MODEL" --max-len "$L" --max-train "$NTRAIN" --seed "$seed" \
      $aug "$@" > "results/logs/${SHORT}__${tag}__seed${seed}.log" 2>&1 \
    && echo "$(date '+%H:%M:%S') done   ${tag} seed ${seed}" \
    || echo "$(date '+%H:%M:%S') FAILED ${tag} seed ${seed} (see results/logs)"
}

run swapaug 42 512                    # main configuration
run plain   42 512                    # swap augmentation ablation
run swapaug 42 256 --eval-bs 16       # truncation ablation: shorter
run swapaug 42 1024 --bs 2 --accum 16 --eval-bs 4   # truncation ablation: longer (same effective batch)
run swapaug 43 512                    # extra seeds for the main configuration
run swapaug 44 512
run plain   43 512                    # extra seeds for the no-swap-augmentation variant
run plain   44 512
run swapaug 43 256 --eval-bs 16       # extra seeds for the truncation ablation
run swapaug 44 256 --eval-bs 16
run swapaug 43 1024 --bs 2 --accum 16 --eval-bs 4
run swapaug 44 1024 --bs 2 --accum 16 --eval-bs 4
echo "$(date '+%H:%M:%S') grid finished"
