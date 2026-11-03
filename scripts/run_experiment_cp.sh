#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export JAX_ENABLE_X64=True
export XLA_PYTHON_CLIENT_PREALLOCATE=false

MODE="${1:-all}"
CLEARPOSE_ROOT="${3:-./clearpose}"
case "$MODE" in
    anchord|anchord_no_smoothing|anchord_no_patches|global_affine|sensor_inpainting|depth_anything_v3_metric)
        METHODS=("$MODE") ;;
    all)
        METHODS=(anchord anchord_no_smoothing anchord_no_patches global_affine sensor_inpainting depth_anything_v3_metric) ;;
    *)
        echo "Usage: $0 [anchord|anchord_no_smoothing|anchord_no_patches|global_affine|sensor_inpainting|depth_anything_v3_metric|all] [test-set|all] [clearpose_root]"
        exit 1 ;;
esac

TESTSET="${2:-all}"
case "$TESTSET" in
    new_background|heavy_occlusion|opaque_objects|transluent_cover|non_planar|liquid)
        TESTSETS=("$TESTSET") ;;
    all)
        TESTSETS=(new_background heavy_occlusion opaque_objects transluent_cover non_planar liquid) ;;
    *)
        echo "Unknown ClearPose test set: $TESTSET"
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

    for TESTSET in "${TESTSETS[@]}"; do
        OVERRIDES=(
            dataset=clearpose
            dataset.clearpose.data_root="$CLEARPOSE_ROOT"
            dataset.clearpose.test_type="$TESTSET"
            method="$METHOD"
            method."$PARAMETERS".height=480
            method."$PARAMETERS".width=640
        )
        if [[ "$PARAMETERS" == anchord ]]; then
            OVERRIDES+=(method.anchord.patch_size=48)
        fi
        python -m research.evaluation.evaluator "${OVERRIDES[@]}"
    done
done
