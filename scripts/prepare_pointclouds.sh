#!/usr/bin/env bash
set -euo pipefail

SCENE=88cf747085
SCANNET_ROOT="${1:-./scannetpp}"

# Precompute Monocular DA3 depth used by AnchorD.
python -m research.precompute_depth \
    --scannetpp \
    --scannetpp_root "$SCANNET_ROOT/data"

# Predicted depth maps.
python -m research.visualize_scannet \
    --precompute-depth --model anchord --scene "$SCENE" \
    --scannet-root "$SCANNET_ROOT"

python -m research.visualize_scannet \
    --precompute-depth --model dav3_metric --scene "$SCENE" \
    --scannet-root "$SCANNET_ROOT"

# Per-frame point clouds for all three modalities.
for MODEL in iphone dav3_metric anchord; do
    python -m research.visualize_scannet \
        --precompute-point-clouds --model "$MODEL" --scene "$SCENE" \
        --scannet-root "$SCANNET_ROOT"
done
