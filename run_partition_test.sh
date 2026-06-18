#!/usr/bin/env bash
# Demonstrates op partitioning: linalg.matmul → EmuNPU, everything else → CPU.
#
# Expected output:
#   "[emu_npu] matmul triggered" prints ONCE (from matmul_on_npu only)
#   Both matmul_on_npu and add_on_cpu report [PASSED]
#   add_on_cpu produces NO emu_npu output (ran on llvm-cpu / local-sync)
set -e
set -o pipefail

TOOLS=/home/Hamza/iree-build/tools
MLIR=/home/Hamza/iree/tests/e2e/emu_npu/partition_test.mlir
VMFB=/home/Hamza/iree/tests/e2e/emu_npu/partition_test.vmfb

echo "========================================================"
echo " Step 1: Compile with two devices"
echo "   device 0 = emu_npu   (gets linalg.matmul dispatches)"
echo "   device 1 = local     (gets everything else via llvm-cpu)"
echo "========================================================"
$TOOLS/iree-compile \
    --iree-hal-target-device=emu_npu \
    --iree-hal-target-device=local \
    --iree-hal-local-target-device-backends=llvm-cpu \
    "$MLIR" \
    -o "$VMFB"
echo "Compiled → $VMFB"
echo ""

echo "========================================================"
echo " Step 2: Run both functions"
echo "   Watch for '[emu_npu] matmul triggered' — should appear"
echo "   for matmul_on_npu only, NOT for add_on_cpu."
echo "========================================================"
$TOOLS/iree-check-module \
    --device=emu_npu \
    --device=local-sync \
    --module="$VMFB"

echo ""
echo "========================================================"
echo " Done. If you saw '[emu_npu] matmul triggered' once and"
echo " both tests PASSED, partitioning is working correctly."
echo "========================================================"
