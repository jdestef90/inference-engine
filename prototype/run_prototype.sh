#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SCRATCH_DIR="${SCRIPT_DIR}/.scratch_PROTOTYPE"

KEEP_SCRATCH=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--keep" ]]; then
        KEEP_SCRATCH=1
    else
        EXTRA_ARGS+=("$arg")
    fi
done

cleanup() {
    if [[ "$KEEP_SCRATCH" -eq 0 && -d "$SCRATCH_DIR" ]]; then
        rm -rf "$SCRATCH_DIR"
    fi
}
trap cleanup EXIT

mkdir -p "$SCRATCH_DIR"

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD_DIR" -j8

"${BUILD_DIR}/m1_hotpath_prototype" --scratch-dir "$SCRATCH_DIR" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
