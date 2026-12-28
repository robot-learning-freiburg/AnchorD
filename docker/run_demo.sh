#!/usr/bin/env bash
# Table II of the paper: monocular depth for SprayD, the six methods, then an independent check of the saved depth maps.
set -euo pipefail

DATA_DIR="${DATA_DIR:-/data}"
RESULTS_DIR="${RESULTS_DIR:-$DATA_DIR/results}"
METHODS="${METHODS:-anchord anchord_no_smoothing anchord_no_patches global_affine sensor_inpainting depth_anything_v3_metric}"
LIMIT="${LIMIT:-0}"
export DATA_DIR RESULTS_DIR METHODS LIMIT

if [[ ! -d "$DATA_DIR/sprayd" || ! -d "$DATA_DIR/huggingface" ]]; then
    echo "[demo] no data in $DATA_DIR: run docker/fetch_data.sh <data> on the host and mount <data> there"
    echo "[demo] RESULT: FAIL (no data)"
    exit 1
fi
mkdir -p "$RESULTS_DIR"

# The authors' own step; frames that are already there are skipped.
python -m research.precompute_depth --sprayd --sprayd_root "$DATA_DIR/sprayd"

for method in $METHODS; do
    python docker/demo/evaluate.py --method "$method" --limit "$LIMIT"
done

python docker/demo/verify.py
