#!/usr/bin/env bash
set -e
set -o pipefail

TOOLS="/home/Hamza/iree-build/tools"
MLIR_SRC="/home/Hamza/iree/tests/e2e/emu_npu/matmul.mlir"
VMFB="/home/Hamza/npu_matmul.vmfb"

if [ ! -d "$TOOLS" ]; then
    echo "Error: Tools directory not found at $TOOLS" >&2
    exit 1
fi

echo "=== Compiling matmul.mlir for npu ==="
"$TOOLS/iree-compile" \
    --iree-hal-target-backends=npu \
    --mlir-print-ir-after-all \
    "$MLIR_SRC" \
    -o "$VMFB"


echo "=== Testing on npu device ==="
"$TOOLS/iree-check-module" \
    --device=npu \
    --module="$VMFB"

echo "=== Running on npu device ==="
"$TOOLS/iree-run-module" \
    --device=npu \
    --module="$VMFB"

echo "=== Done ==="
