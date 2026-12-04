#!/usr/bin/env bash
# Build kaggle/bundle/comp6721-deberta-bundle.zip for upload as a PRIVATE Kaggle dataset.
# Contains: the code the trainer needs, the team's split files, and the pinned
# DeBERTa-v3-xsmall snapshot (so the notebook needs no internet).
set -euo pipefail
cd "$(dirname "$0")/.."
REV=4b419818330868dff6a60ad3e6b1c730f8b8c0c6
OUT=kaggle/bundle; STAGE=$OUT/stage/project
rm -rf "$OUT"; mkdir -p "$STAGE/scripts" "$STAGE/data/splits"
cp -R src "$STAGE/src"; rm -rf "$STAGE/src/__pycache__"
cp scripts/train_pairwise_deberta.py "$STAGE/scripts/"
cp data/splits/manifest.json data/splits/split_ids.csv "$STAGE/data/splits/"
SNAP=data/cache/huggingface/models--microsoft--deberta-v3-xsmall/snapshots/$REV
DEST=$STAGE/hf/models--microsoft--deberta-v3-xsmall
mkdir -p "$DEST/snapshots/$REV" "$DEST/refs"
cp -L "$SNAP"/* "$DEST/snapshots/$REV/"
echo -n "$REV" > "$DEST/refs/main"
(cd "$OUT/stage" && zip -qr ../comp6721-deberta-bundle.zip project)
rm -rf "$OUT/stage"
ls -lh "$OUT/comp6721-deberta-bundle.zip"
