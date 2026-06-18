# EmuNPU Integration Guide

How the emulated NPU backend was added to IREE — covering every file touched,
why each piece exists, and how the two halves (compiler and runtime) communicate.

---

## Overview

EmuNPU is a minimal, self-contained NPU emulator built on top of IREE's
compiler/runtime plugin system. It teaches the full end-to-end path without
the complexity of a real vendor ISA:

```
MLIR (linalg.matmul)
        │
        ▼  [compiler/plugins/target/EmuNPU/]
FlatBuffer binary (.vmfb)
        │
        ▼  [runtime/src/iree/hal/drivers/emu_npu/]
C ISA simulator → correct f32 output
```

The two halves talk through:
1. A **format string** `"emu_npu-npu-fb"` that routes the binary to the right driver.
2. A **FlatBuffer schema** (`iree/schemas/emu_npu_executable_def.fbs`) that defines the binary layout.
3. A fixed **instruction encoding** (20 bytes/instruction, see `emu_npu_sim.h`).

---

## Files Added

### Compiler — `compiler/plugins/target/EmuNPU/`

| File | Purpose |
|------|---------|
| `EmuNPUTarget.cpp` | The entire compiler backend: target device/backend registration, workgroup-count pass, and `serializeExecutable` which walks linalg.matmul and emits MATMUL+RETURN instructions into a FlatBuffer. |
| `test/matmul.mlir` | Lit test: compile a matmul, check the IR survives the pipeline. |
| `CMakeLists.txt` | Registers the plugin with `iree_compiler_define_plugin`. |

**What `serializeExecutable` does:**  
It does not lower IR at all. Instead it walks the untouched `linalg.matmul`,
reads the static M/K/N dimensions from the shaped-type operands, and writes a
2-instruction byte array: `[MATMUL opcode | lhs_binding=0 | rhs_binding=1 |
out_binding=2 | M | N | K]` + `[RETURN opcode]`. That 40-byte blob is stored in
the FlatBuffer as `EntryPointDef.npu_code`.

One pass does run: `EmuNPUResolveWorkgroupCountPass` replaces the
`dispatch.workgroup_count_from_slice` placeholder with `{1,1,1}`, because the
normal codegen that would resolve it is skipped.

---

### Runtime — `runtime/src/iree/hal/drivers/emu_npu/`

| File | Purpose |
|------|---------|
| `emu_npu_sim.h/.c` | The C ISA simulator. Defines `emu_npu_instruction_t` (the 20-byte encoding) and `emu_npu_execute()`, which loops over instructions and dispatches to opcode handlers (`EMU_NPU_OP_MATMUL`, `EMU_NPU_OP_RETURN`). |
| `emu_npu_sim_test.cc` | GoogleTest unit tests for the simulator in isolation (no HAL, no device). |
| `command_buffer.h/.c` | Record-then-replay HAL command buffer. Records `DISPATCH`, `COPY`, and `FILL` commands into a flat tagged-union array (`iree_hal_emu_npu_cmd_t`). Exposes `iree_hal_emu_npu_command_buffer_commands()` for `device.c` to replay. |
| `device.h/.c` | The HAL device. `queue_execute()` replays the command buffer: runs DISPATCH commands through the C simulator and executes COPY commands with `memcpy` (needed to initialize constants from rodata into device buffers). |
| `executable.h/.c` | Parses the FlatBuffer, stores `npu_code` bytes per entry point. |
| `executable_cache.h/.c` | Caches compiled executables by format string. |
| `driver.h/.c` | HAL driver registration; `iree_hal_emu_npu_driver_create()`. |
| `registration/` | `iree_hal_emu_npu_register_driver()` — wired into IREE's driver registry at startup. |
| `api.h` | Public C API for external callers. |
| `channel.h/.c`, `event.h/.c`, `semaphore.h/.c` | Minimal HAL object stubs (no multi-device collectives, no GPU events). |
| `CMakeLists.txt` | `iree_hal_driver` target; links simulator + all HAL object files. |

---

## Data Flow for a Matmul

```
1. iree-compile  →  finds linalg.matmul(M=2, K=3, N=2)
                    emits FlatBuffer with:
                      entry_points[0].npu_code = [MATMUL lhs=0 rhs=1 out=2 M=2 N=2 K=3,
                                                   RETURN]

2. iree-run-module / iree-check-module loads .vmfb, calls __init:
     - allocator.import()  →  maps rodata (lhs, rhs, expected const) as a device buffer
     - device.queue.alloca()  →  allocates output buffer (+ space for the expected const)
     - builds command buffer via fn1:
         command_buffer.dispatch(executable, bindings=[lhs_subspan, rhs_subspan, out_subspan])
         command_buffer.copy_buffer(src=rodata@0, dst=out_buf@64, len=16)
                                                  ^^^^^^^^^^^^^^^^^^^^^^^^^
                                       copies [[58,64],[139,154]] constant into the buffer

3. queue.execute.indirect  →  device.c replays:
     DISPATCH  →  emu_npu_execute() computes matmul → writes [58,64,139,154] to out[0..15]
     COPY      →  memcpy(rodata[0..15], out_buf[64..79])  →  expected const in place

4. check.expect_almost_eq  →  compares out[0..15] vs out[64..79]  →  PASS
```

---

## Key Design Decisions

**Why a tagged-union command list instead of a dispatch-only array?**  
The IREE stream lowering emits `copy_buffer` commands alongside dispatches (e.g.
to initialize constants into device-visible memory). Without recording and
replaying copies, any tensor constant the compiler embeds in the vmfb would read
back as zeros at runtime.

**Why does `serializeExecutable` skip lowering?**  
The EmuNPU ISA's `MATMUL` opcode is semantically identical to `linalg.matmul`,
so there is nothing to lower — reading M/N/K from the type and writing 20 bytes
is the entire "codegen". Real backends (LLVMCPU, ROCM) fill
`buildTranslationPassPipeline` with tiling, vectorization, and ISA lowering.

**Why `getBufferAttr` instead of `getHeaderPrefixedBufferAttr`?**  
The runtime's `executable.c` reads the FlatBuffer directly with
`iree_hal_emu_npu_ExecutableDef_verify_as_root`, which expects the FlatBuffer's
own `"ENP1"` file identifier at byte 0. The prefixed variant prepends a 64-byte
IREE header that the runtime does not skip, causing an identifier mismatch.

---

## Running the Tests

```bash
# Simulator unit tests (pure C, no HAL)
ctest -R emu_npu_sim_test -V

# Full end-to-end: compile → run → compare
cd ~/iree && ./run_emu_npu.sh

# Or via ctest
cd ~/iree-build && ctest -R emu_npu --output-on-failure
```

---

## Extending EmuNPU

To add a new op (e.g. elementwise add):

1. **Simulator** (`emu_npu_sim.h`): add `EMU_NPU_OP_ADD = 2` and implement the handler in `emu_npu_sim.c`.
2. **Compiler** (`EmuNPUTarget.cpp`): in `serializeExecutable`, detect `linalg.generic` with an add body and emit the new instruction bytes.
3. **Test**: add a new function to `tests/e2e/emu_npu/matmul.mlir` (or a new file) and register it in `CMakeLists.txt` with `iree_check_single_backend_test_suite`.
