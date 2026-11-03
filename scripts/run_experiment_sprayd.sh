#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export JAX_ENABLE_X64=True
export XLA_PYTHON_CLIENT_PREALLOCATE=false

MODE="${1:-all}"
SPRAYD_ROOT="${2:-./sprayd}"
case "$MODE" in
    anchord|anchord_no_smoothing|anchord_no_patches|global_affine|sensor_inpainting|depth_anything_v3_metric)
        METHODS=("$MODE") ;;
    all)
        METHODS=(anchord anchord_no_smoothing anchord_no_patches global_affine sensor_inpainting depth_anything_v3_metric) ;;
    *)
        echo "Usage: $0 [anchord|anchord_no_smoothing|anchord_no_patches|global_affine|sensor_inpainting|depth_anything_v3_metric|all] [sprayd_root]"
        exit 1 ;;
esac

for METHOD in "${METHODS[@]}"; do
    case "$METHOD" in
        anchord|anchord_no_smoothing) PARAMETERS=anchord ;;
        anchord_no_patches) PARAMETERS=anchord_no_patches ;;
        global_affine) PARAMETERS=global_affine ;;
        sensor_inpainting) PARAMETERS=sensor_inpainting ;;
        depth_anything_v3_metric) PARAMETERS=depth_anything_v3_metric ;;
    esac

    python -m research.evaluation.evaluator \
        dataset=sprayd \
        "dataset.sprayd.data_root=$SPRAYD_ROOT" \
        method="$METHOD" \
        method."$PARAMETERS".height=720 \
        method."$PARAMETERS".width=1280
done
