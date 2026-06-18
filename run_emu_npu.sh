# #!/usr/bin/env bash
# set -e
# set -o pipefail

# TOOLS=/home/Hamza/iree-build/tools
# VMFB=/home/Hamza/mm.vmfb

# echo "=== Compiling matmul.mlir for emu_npu ==="
# $TOOLS/iree-compile --iree-hal-target-backends=emu_npu /home/Hamza/iree/tests/e2e/emu_npu/matmul.mlir \
#     -o "$VMFB"

# echo "=== Testing on emu_npu device ==="
# $TOOLS/iree-check-module \
#     --module="$VMFB" \
#     --device=emu_npu

# echo "=== Running on emu_npu device ==="
# $TOOLS/iree-run-module \
#     --module="$VMFB" \
#     --device=emu_npu

# echo "=== Done ==="


#!/usr/bin/env bash
set -e
set -o pipefail

# Define binary paths and files
TOOLS="/home/Hamza/iree-build/tools"
MLIR_SRC="/home/Hamza/iree/tests/e2e/emu_npu/matmul.mlir"
VMFB="/home/Hamza/mm.vmfb"

# Ensure the build tools directory exists
if [ ! -d "$TOOLS" ]; then
    echo "Error: Tools directory not found at $TOOLS" >&2
    exit 1
fi

echo "=== Compiling matmul.mlir for emu_npu ==="
"$TOOLS/iree-compile" \
    --iree-hal-target-backends=emu_npu \
    "$MLIR_SRC" \
    -o "$VMFB"

/home/Hamza/iree-build/tools/iree-compile \
    --iree-hal-target-backends=emu_npu \
    --print-after-all \
    /home/Hamza/iree/tests/e2e/emu_npu/matmul.mlir 



echo "=== Testing on emu_npu device ==="
# Check if this is an automated test suite containing check dialect assertions
"$TOOLS/iree-check-module" \
    --device=emu_npu \
    --module="$VMFB"

echo "=== Running on emu_npu device ==="
# Explicitly supply arbitrary matrix inputs to satisfy the matmul signature.
# Adjust the input shapes (e.g. 1x1024xf32) to match your exact .mlir file.
"$TOOLS/iree-run-module" \
    --device=emu_npu \
    --module="$VMFB" \
#    --function=matmul \
#    --input="1x1024xf32=1" \
#    --input="1024x1024xf32=2"

echo "=== Done ==="
