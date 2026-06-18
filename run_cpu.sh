#!/usr/bin/env bash
set -e
set -o pipefail

TOOLS=/home/Hamza/iree-build/tools
VMFB=/home/Hamza/mm.vmfb

echo "=== Compiling matmul.mlir for emu_npu ==="
$TOOLS/iree-compile --iree-hal-target-backends=llvm-cpu /home/Hamza/iree/tests/e2e/emu_npu/matmul.mlir \
    -o "$VMFB"

echo "=== Running on emu_npu device ==="
$TOOLS/iree-run-module \
    --module="$VMFB" \
    --device=llvm-cpu

echo "=== Done ==="
