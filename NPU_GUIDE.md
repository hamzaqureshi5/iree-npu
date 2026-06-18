# NPU Build, Test and Run Guide

This guide covers building IREE with NPU support, running the tests, and doing a full end-to-end compile + run on the NPU simulator.

---

## 1. Build

```bash
conda activate iree
cd ~/iree
bash build.sh
```

Build output goes to `~/iree-build/`.  
The script enables `-DIREE_TARGET_BACKEND_NPU=ON` and `-DIREE_HAL_DRIVER_NPU=ON` automatically.

---

## 2. Run Tests

### 2.1 Compiler test (FileCheck / lit)

Verifies `iree-compile` produces a valid NPU FlatBuffer containing a real ELF binary.

```bash
cd ~/iree-build
ctest -I 126,126 --output-on-failure
```

Expected: `100% tests passed`

### 2.2 Simulator unit test (GoogleTest)

Exercises the low-level ISA simulator (`npu_sim.c`) directly with hand-crafted instruction streams.

```bash
cd ~/iree-build
ctest -I 1321,1321 --output-on-failure
```

Expected: `100% tests passed`

### 2.3 Both at once

```bash
cd ~/iree-build
ctest -I 126,126 -I 1321,1321 --output-on-failure
```

---

## 3. End-to-End: Compile and Run

### Hardware constraint

The NPU `MATMUL` instruction operates on **2×2 int32** matrices only (4 elements × 4 bytes = 16 bytes per matrix). Use `tensor<2x2xi32>` inputs.

### Step 1 — Write the MLIR source

```bash
cat > /tmp/matmul.mlir << 'EOF'
func.func @matmul(%lhs: tensor<2x2xi32>, %rhs: tensor<2x2xi32>) -> tensor<2x2xi32> {
  %init = tensor.empty() : tensor<2x2xi32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<2x2xi32>, tensor<2x2xi32>)
                          outs(%init : tensor<2x2xi32>) -> tensor<2x2xi32>
  return %result : tensor<2x2xi32>
}
EOF
```

### Step 2 — Compile to VMFB

```bash
~/iree-build/tools/iree-compile \
  --iree-hal-target-device=npu \
  /tmp/matmul.mlir \
  -o /tmp/matmul.vmfb
```

This embeds a real NPU ELF object (compiled by the LLVM NPU backend) inside the FlatBuffer.

### Step 3 — Run on the NPU simulator

```bash
~/iree-build/tools/iree-run-module \
  --device=npu \
  --module=/tmp/matmul.vmfb \
  --function=matmul \
  --input="2x2xi32=1,0,0,1" \
  --input="2x2xi32=5,6,7,8"
```

Expected output:
```
EXEC @matmul
result[0]: hal.buffer_view
2x2xi32=[5 6][7 8]
```

### Step 4 — Non-trivial matmul

```bash
~/iree-build/tools/iree-run-module \
  --device=npu \
  --module=/tmp/matmul.vmfb \
  --function=matmul \
  --input="2x2xi32=1,2,3,4" \
  --input="2x2xi32=5,6,7,8"
```

Expected: `[[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]]` = `[19 22][43 50]`

---

## 4. Inspect the VMFB

To verify the NPU ELF is embedded (look for ELF magic `7f 45 4c 46`):

```bash
~/iree-build/tools/iree-dump-module /tmp/matmul.vmfb
```

---

## 5. Architecture at a Glance

```
iree-compile  (compiler/plugins/target/NPU/NPUTarget.cpp)
  └─ NPUELFEmitter::buildELF()       builds LLVM IR
       └─ LLVM NPU backend           SelectionDAG → ELF
            └─ npu-npu-fb FlatBuffer stored in VMFB

iree-run-module  (--device=npu)
  └─ device.c : queue_execute()
       └─ npu_exec.cpp               thin C++ wrapper
            └─ npu_driver.cpp        loads ELF, manages NPU heap
                 └─ npu_sim.cpp      fetch / decode / execute NPU ISA
```

| Component | Path |
|---|---|
| Compiler plugin | `compiler/plugins/target/NPU/NPUTarget.cpp` |
| Runtime HAL driver | `runtime/src/iree/hal/drivers/npu/` |
| LLVM NPU backend | `third_party/llvm-project/llvm/lib/Target/NPU/` |
| Driver + simulator | `third_party/llvm-project/llvm/tools/npu-sim/` |
| Compiler lit test | `compiler/plugins/target/NPU/test/matmul.mlir` |
| Simulator unit test | `runtime/src/iree/hal/drivers/npu/npu_sim_test.cc` |
| ISA reference | `third_party/llvm-project/llvm/docs/NPU.rst` |
