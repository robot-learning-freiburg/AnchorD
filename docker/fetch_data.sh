#!/usr/bin/env bash
# Download SprayD and the pinned Depth Anything 3 weights into <data>. Resumable: run it again after an interruption.
# Usage: docker/fetch_data.sh <data> [sprayd|weights|all]
set -euo pipefail

DATA="${1:?usage: $0 <data> [sprayd|weights|all]}"
PART="${2:-all}"
SPRAYD_URL="https://anchord.cs.uni-freiburg.de/datasets/sprayd.zip" # the link in the README gives a 404
SPRAYD_BYTES=575575625
MONO_REV=f465978e618db8cc79c83b8bbf24964857db1875
METRIC_REV=4010e39f3634a45bc60553321fb49fb760bd594e
MONO_SHA=7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960
METRIC_SHA=bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776

mkdir -p "$DATA"

fetch() { # url file
    curl -fL --no-progress-meter --retry 20 --retry-delay 5 --retry-all-errors -C - -o "$2" "$1"
}

if [[ "$PART" != weights && ! -d "$DATA/sprayd" ]]; then
    zip="$DATA/sprayd.zip"
    if [[ "$(stat -c %s "$zip" 2>/dev/null || echo 0)" != "$SPRAYD_BYTES" ]]; then
        fetch "$SPRAYD_URL" "$zip"
    fi
    rm -rf "$DATA/sprayd_unpack"
    mkdir "$DATA/sprayd_unpack"
    unzip -q "$zip" -d "$DATA/sprayd_unpack"
    scene="$(find "$DATA/sprayd_unpack" -maxdepth 3 -type d -name scene001 | head -n 1)"
    mv "$(dirname "$scene")" "$DATA/sprayd"
    rm -rf "$DATA/sprayd_unpack"
fi

# Same folder layout as the Hugging Face cache, so that from_pretrained() works offline.
weights() { # name revision sha256
    local repo="$DATA/huggingface/hub/models--depth-anything--$1"
    local snap="$repo/snapshots/$2"
    mkdir -p "$snap" "$repo/refs"
    printf '%s' "$2" > "$repo/refs/main"
    if [[ ! -f "$snap/config.json" ]]; then
        fetch "https://huggingface.co/depth-anything/$1/resolve/$2/config.json" "$snap/config.json"
    fi
    if [[ ! -f "$snap/model.safetensors" ]]; then
        fetch "https://huggingface.co/depth-anything/$1/resolve/$2/model.safetensors" "$repo/model.part"
        echo "$3  $repo/model.part" | sha256sum -c -
        mv "$repo/model.part" "$snap/model.safetensors"
    fi
}

if [[ "$PART" != sprayd ]]; then
    weights DA3MONO-LARGE "$MONO_REV" "$MONO_SHA"
    weights DA3METRIC-LARGE "$METRIC_REV" "$METRIC_SHA"
fi
echo "data ready in $DATA"
