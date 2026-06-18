# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build System

IREE uses **CMake** as its primary build system (Ninja generator). Bazel is legacy and largely auto-converted from CMake.

**Configure and build** (build directory lives at `../iree-build/`):
```bash
cmake -G Ninja -B ../iree-build/ -S . \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DIREE_ENABLE_ASSERTIONS=ON \
    -DIREE_ENABLE_SPLIT_DWARF=ON \
    -DIREE_ENABLE_THIN_ARCHIVES=ON \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DIREE_ENABLE_LLD=ON \
    -DIREE_TARGET_BACKEND_ROCM=ON \
    -DIREE_HAL_DRIVER_HIP=ON \
    -DIREE_BUILD_PYTHON_BINDINGS=ON \
    -DPython3_EXECUTABLE="$(which python3)"

cmake --build ../iree-build/ -j40
```

**Install Python bindings** after building:
```bash
CMAKE_INSTALL_METHOD=ABS_SYMLINK python -m pip install -e ../iree-build/compiler
CMAKE_INSTALL_METHOD=ABS_SYMLINK python -m pip install -e ../iree-build/runtime
```

Key CMake toggles: `IREE_BUILD_COMPILER`, `IREE_BUILD_TESTS`, `IREE_BUILD_PYTHON_BINDINGS`, `IREE_TARGET_BACKEND_ROCM`, `IREE_HAL_DRIVER_HIP`, `IREE_HAL_DRIVER_CUDA`, `IREE_TARGET_BACKEND_CUDA`.

## Running Tests

All `ctest` commands run from `../iree-build/`.

**Run a specific compiler (MLIR/lit) test:**
```bash
ctest -R iree/compiler/Dialect/VM/Conversion/MathToVM/test/arithmetic_ops.mlir.test
```

**Run a specific runtime (C++/GoogleTest) test:**
```bash
ctest -R iree/base/bitfield_test
```

**Run all tests in parallel:**
```bash
export CTEST_PARALLEL_LEVEL=$(nproc)
ctest
```

**Filter tests by label or pattern:**
```bash
ctest -R <regex-pattern>
```

## Linting and Formatting

Linting runs via **pre-commit hooks**:
```bash
pre-commit run --all-files
```

Key tools: `clang-format` (C/C++), `black` (Python), `buildifier` (Bazel BUILD files), `markdownlint` (docs), `typos` (spell check).

- Compiler code follows **LLVM/MLIR style**
- Runtime code follows **Google C++ style**
- Both enforced via `.clang-format` in respective directories

When adding new CMake/Bazel build rules, keep them in sync — the converter `build_tools/bazel_to_cmake/bazel_to_cmake.py` auto-generates CMake from Bazel, so Bazel is the source of truth for build definitions.

## Architecture Overview

IREE is an **end-to-end MLIR-based compiler and runtime** for ML models. The pipeline:

```
ML Framework Input (TF/JAX/PyTorch via StableHLO/TOSA)
    ↓
IREE Compiler  (/compiler/)
  - InputConversion: lower to Flow/Stream/HAL dialects
  - GlobalOptimization: tensor fusion, constant folding
  - Codegen: device-specific kernel generation
  - Translation: serialize to VMFB (FlatBuffer)
    ↓
VMFB artifact
    ↓
IREE Runtime  (/runtime/)
  - VM: bytecode interpreter executing VMFB
  - HAL: Hardware Abstraction Layer (device-agnostic API)
  - HAL Drivers: Vulkan, Metal, CUDA, HIP/ROCm, CPU local-sync/task
  - Task: multi-threaded async execution engine
```

### Major Subsystems

**Compiler** (`compiler/src/iree/compiler/`):
- `Dialect/` — IREE-specific MLIR dialects: `Flow` (tensor scheduling), `Stream` (async device placement), `HAL` (hardware abstraction), `VM` (virtual machine bytecode), `Util` (shared types)
- `Codegen/` — backend-specific lowering: `LLVMCPU/`, `GPU/`, `SPIRV/`, `VMVX/`
- `InputConversion/` — frontends for StableHLO, TOSA, etc.
- `GlobalOptimization/` — cross-op optimizations before codegen
- `API/` — public C and Python compiler APIs

**Runtime** (`runtime/src/iree/`):
- `hal/` — HAL core + per-driver directories: `cuda/`, `amdgpu/`, `vulkan/`, `metal/`, `local_sync/`, `local_task/`
- `vm/` — bytecode VM: loading, execution, ABI
- `task/` — multi-threaded task execution system
- `base/` — types, allocators, platform utilities
- `schemas/` — FlatBuffer schema definitions for VMFB format

**Tools** (`tools/`): `iree-compile`, `iree-opt`, `iree-run-module`, `iree-benchmark-module`, `iree-dump-module`

**Tests** (`tests/`): `e2e/` end-to-end tests; `compiler_driver/` CLI tests; `transform_dialect/` transform IR tests

### Compiler Backends / Runtime Drivers Pairing

| Target Backend (compiler) | HAL Driver (runtime) |
|---|---|
| `llvm-cpu` | `local-sync` / `local-task` |
| `vulkan-spirv` | `vulkan` |
| `metal-spirv` | `metal` |
| `cuda` | `cuda` |
| `rocm` | `hip` (amdgpu) |
| `vmvx` | `local-task` |

### Compiler Test Conventions

- Lit tests (`.mlir` files) test compiler passes using FileCheck — use `iree-opt` (not `mlir-opt`)
- Test files for op printing/parsing: `.../IR/test/{OP_CATEGORY}_ops.mlir`
- Test files for folding/canonicalization: `.../IR/test/{OP_CATEGORY}_folding.mlir`
- Tests live in `test/` directories adjacent to the code they test
- CMakeLists use `iree_lit_test_suite` / `iree_lit_test`; runtime uses `iree_cc_test`

### Runtime Test Conventions

- C++ tests use GoogleTest; include `iree/testing/gtest.h` (not gtest headers directly)
- Test file `foo_test.cc` lives next to `foo.cc` in the same directory

## EmuNPU (Local Custom Plugin)

This tree carries a local NPU emulator **not present in upstream IREE**:

- **Compiler target backend**: `compiler/plugins/target/EmuNPU/EmuNPUTarget.cpp` — CMake flag `-DIREE_TARGET_BACKEND_EMU_NPU=ON`
- **Runtime HAL driver**: `runtime/src/iree/hal/drivers/emu_npu/` — CMake flag `-DIREE_HAL_DRIVER_EMU_NPU=ON`
- Core simulation logic lives in `emu_npu_sim.c` / `emu_npu_sim.h`

Both flags are enabled in `build.sh`.

## Plugin System

Out-of-tree plugins are supported via `-DIREE_CMAKE_PLUGIN_PATHS`. Examples in `samples/compiler_plugins/`. Plugins can add input dialects, codegen backends, or HAL drivers without modifying the core tree.

## Tracing / Profiling

- Runtime tracing: `-DIREE_ENABLE_RUNTIME_TRACING=ON` (Tracy integration)
- Compiler tracing: `-DIREE_ENABLE_COMPILER_TRACING=ON`
- Tracy build: `-DIREE_BUILD_TRACY=ON`
- RenderDoc: `-DIREE_ENABLE_RENDERDOC_PROFILING=ON`
