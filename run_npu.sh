#!/usr/bin/env bash
set -e
set -o pipefail

TOOLS="/home/Hamza/iree-build/tools"
MLIR_SRC="/home/Hamza/iree/compiler/plugins/target/NPU/test/matmul_e2e.mlir"
VMFB="/home/Hamza/iree/compiler/plugins/target/NPU/test/matmul_e2e.vmfb"

if [ ! -d "$TOOLS" ]; then
    echo "Error: Tools directory not found at $TOOLS" >&2
    exit 1
fi

echo "=== Compiling matmul_e2e.mlir for npu ==="
"$TOOLS/iree-compile" \
    --iree-hal-target-device=npu \
    "$MLIR_SRC" \
    -o "$VMFB"

echo "=== Running on npu device ==="
"$TOOLS/iree-run-module" \
    --device=npu \
    --module="$VMFB" \
    --function=matmul \
    --input="2x2xi32=1,2,3,4" \
    --input="2x2xi32=5,6,7,8"

echo "=== Done ==="
