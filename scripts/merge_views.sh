#!/usr/bin/env bash
set -euo pipefail

SCENE=88cf747085
SCANNET_ROOT="${1:-./scannetpp}"

merge_views() {
    local model="$1"
    shift
    python -m research.visualize_scannet \
        --viz3D --model "$model" --scene "$SCENE" \
        --scannet-root "$SCANNET_ROOT" "$@"
    python -m research.visualize_scannet \
        --viz3D --model "$model" --scene "$SCENE" \
        --scannet-root "$SCANNET_ROOT" "$@" \
        --color-gradient
}

for MODEL in iphone dav3_metric anchord; do
    # One view: frame 74.
    merge_views "$MODEL" --idxs 74

    # Four views: frames 74, 85, 97, and 109.
    merge_views "$MODEL" --idxs 74 85 97 109

    # 35 views: frames 74 through 108 (stop index 109 is exclusive).
    merge_views "$MODEL" --start-stop-step 74 109 1
done
