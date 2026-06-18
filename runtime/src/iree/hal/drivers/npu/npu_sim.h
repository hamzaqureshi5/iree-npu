// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU simulator — 32-bit NPU ISA decoder
// =============================================================================
//
// This file defines the binary ABI between the compiler backend and the
// runtime simulator.  The instruction encoding is the 32-bit NPU ISA produced
// by the LLVM NPU MCCodeEmitter (third_party/llvm-project/llvm/lib/Target/NPU).
//
// INSTRUCTION FORMAT
// -------------------
// All NPU instructions are 32 bits wide, little-endian.  Field positions
// (from NPUInstrFormats.td):
//
//   R-type  [31:26]=opcode [25:21]=rd [20:16]=rs1 [15:11]=rs2 [10:0]=0
//   I-type  [31:26]=opcode [25:21]=rd [20:16]=rs1 [15:0]=imm16
//   T-type  [31:26]=opcode [25:21]=rd [20:16]=rs1 [15:11]=rs2 [10:0]=0
//
// PROGRAM PROTOCOL
// -----------------
// NPUTarget.cpp emits one small program per kernel.  For a matmul:
//
//   li   r0, <out_binding>   ; destination matrix C (binding table index)
//   li   r1, <lhs_binding>   ; source matrix A
//   li   r2, <rhs_binding>   ; source matrix B
//   li   r3, M
//   li   r4, N
//   li   r5, K
//   matmul r0, r1, r2        ; C = A * B  (simulator reads dims from r3/r4/r5)
//   ret
//
// WHY A BINDING TABLE?
// Real NPUs receive buffer indices (not raw pointers) so the compiler can
// generate code without knowing runtime addresses.  At dispatch time device.c
// builds npu_binding_t[] and passes it to npu_execute(); the simulator
// indexes the table using register values loaded by LI instructions.

#ifndef IREE_HAL_DRIVERS_NPU_SIM_H_
#define IREE_HAL_DRIVERS_NPU_SIM_H_

#include <stdint.h>

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// NPU ISA opcode constants (bits [31:26] of a 32-bit instruction word)
// =============================================================================
//
// These must stay in sync with the opcode assignments in NPUInstrInfo.td.
// Subset needed by this simulator — full ISA has additional opcodes.

#define NPU_OP_LI     0x0Bu  // I-type: li rd, imm16
#define NPU_OP_MATMUL 0x20u  // T-type: matmul rd, rs1, rs2
#define NPU_OP_RET    0x1Du  // base:   ret  (no operands)

// =============================================================================
// Virtual register file
// =============================================================================
//
// The simulator maintains a 16-register file matching the NPU hardware:
// R0-R13 are general-purpose; R14=LR (link register); R15=SP (stack pointer).
// For our use, R0-R5 hold binding indices and matrix dimensions (see protocol
// above) and the remaining registers are unused.

#define NPU_NUM_REGS 16

typedef struct npu_vm_t {
  uint32_t regs[NPU_NUM_REGS];
} npu_vm_t;

// =============================================================================
// Runtime binding descriptor
// =============================================================================
//
// Before calling `npu_execute()`, device.c maps each HAL buffer to a host
// virtual address using `iree_hal_buffer_map_range()`.  The resulting host
// pointer and byte length are packed here.  The executor indexes this array
// with the binding numbers loaded into registers by LI instructions.

typedef struct npu_binding_t {
  void*            data;        // host-side pointer to mapped buffer data
  iree_host_size_t byte_length; // total mapped size in bytes
} npu_binding_t;

// =============================================================================
// Execution entry point
// =============================================================================
//
// Interprets the 32-bit NPU instruction stream stored in |npu_code| using
// |bindings| as the buffer table.
//
// HOW TO CALL (see device.c for actual usage):
//   1. Map each HAL buffer: iree_hal_buffer_map_range(..., &mapping)
//   2. Build bindings[i] = { mapping.contents.data, mapping.contents.data_length }
//   3. Call npu_execute(entry_point->npu_code, entry_point->npu_code_length,
//                           bindings, binding_count)
//   4. Unmap: iree_hal_buffer_unmap_range(&mapping) for each binding
//
// Returns:
//   IREE_STATUS_OK            — all instructions executed successfully
//   IREE_STATUS_UNIMPLEMENTED — opcode not handled by this simulator
//   IREE_STATUS_OUT_OF_RANGE  — binding index exceeds |binding_count|
iree_status_t npu_execute(const uint8_t*           npu_code,
                               iree_host_size_t          npu_code_length,
                               const npu_binding_t*  bindings,
                               iree_host_size_t          binding_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_SIM_H_
