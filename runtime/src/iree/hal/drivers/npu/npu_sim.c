// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU C ISA Simulator — 32-bit NPU instruction decoder
// =============================================================================
//
// This file is the "NPU chip" — it interprets the 32-bit NPU instruction stream
// that the compiler backend (NPUTarget.cpp) generates using the LLVM NPU
// MCCodeEmitter.
//
// INSTRUCTION PROTOCOL
// ---------------------
// The compiler emits a small program per kernel.  For a matmul:
//
//   li   r0, <out_binding>   ; r0 ← destination matrix C binding index
//   li   r1, <lhs_binding>   ; r1 ← source matrix A binding index
//   li   r2, <rhs_binding>   ; r2 ← source matrix B binding index
//   li   r3, M               ; r3 ← row count of A / row count of C
//   li   r4, N               ; r4 ← col count of B / col count of C
//   li   r5, K               ; r5 ← col count of A = row count of B
//   matmul r0, r1, r2        ; execute matmul
//   ret                      ; end of program
//
// HOW TO REPLACE WITH REAL HARDWARE
// -----------------------------------
// When a real NPU is available, replace npu_exec_matmul() with a vendor
// SDK call.  The instruction decoding, binding table model, and LI handling
// all stay the same.
//
// HOW TO ADD A NEW OPCODE
// ------------------------
// 1. Add an NPU_OP_* constant in npu_sim.h.
// 2. Add a case in the switch below.
// 3. Write a handler function (like npu_exec_matmul).
// 4. Update NPUTarget.cpp to emit the new instruction.

#include "iree/hal/drivers/npu/npu_sim.h"

#include <stdio.h>   // printf
#include <string.h>  // memset

//===----------------------------------------------------------------------===//
// Opcode handlers
//===----------------------------------------------------------------------===//

// Naive row-major triple-loop f32 general matrix multiply.
//
// WHAT IT COMPUTES:
//   out[m][n] = sum_k(lhs[m][k] * rhs[k][n])  for all m in [0,M), n in [0,N)
//
// REPLACEMENT FOR REAL HARDWARE:
// Swap this function body with a call to your hardware SDK matmul routine:
//   vendor_matmul(lhs, rhs, out, M, N, K, VENDOR_DTYPE_F32);
// Everything else (binding table, instruction decoding) stays unchanged.
static void npu_exec_matmul(const float* lhs, const float* rhs, float* out,
                                uint32_t M, uint32_t N, uint32_t K) {
  printf("==================================[NPU] matmul M=%u N=%u K=%u ==================================\n",
         M, N, K);
  memset(out, 0, M * N * sizeof(float));
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t k = 0; k < K; ++k) {
      float a = lhs[m * K + k];
      for (uint32_t n = 0; n < N; ++n) {
        out[m * N + n] += a * rhs[k * N + n];
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// 32-bit NPU instruction stream interpreter
//===----------------------------------------------------------------------===//

// Decode and execute the 32-bit NPU instruction stream.
//
// Each instruction is a 32-bit little-endian word.  Field positions:
//   [31:26] opcode  (6 bits)
//   [25:21] rd      (5 bits, register destination / first source)
//   [20:16] rs1     (5 bits)
//   [15:11] rs2     (5 bits, T-type only)
//   [15:0]  imm16   (16 bits, I-type)
//
// We use memcpy to copy each word into a local uint32_t before decoding —
// this avoids undefined behavior from potentially unaligned FlatBuffer data.
iree_status_t npu_execute(const uint8_t* npu_code,
                              iree_host_size_t npu_code_length,
                              const npu_binding_t* bindings,
                              iree_host_size_t binding_count) {
  if (!npu_code || npu_code_length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "npu: empty instruction stream");
  }

  npu_vm_t vm;
  memset(&vm, 0, sizeof(vm));

  const uint8_t* pc  = npu_code;
  const uint8_t* end = npu_code + npu_code_length;

  while (pc < end) {
    if ((pc + 4) > end) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "npu: truncated instruction at offset %zu",
                              (size_t)(pc - npu_code));
    }

    uint32_t instr;
    memcpy(&instr, pc, 4);
    pc += 4;

    uint8_t  opcode = (uint8_t)((instr >> 26) & 0x3Fu);
    uint8_t  rd     = (uint8_t)((instr >> 21) & 0x1Fu);
    uint8_t  rs1    = (uint8_t)((instr >> 16) & 0x1Fu);
    uint8_t  rs2    = (uint8_t)((instr >> 11) & 0x1Fu);
    uint16_t imm16  = (uint16_t)(instr & 0xFFFFu);

    switch (opcode) {
      // LI rd, imm16 — load zero-extended 16-bit immediate into register.
      // Used to set up binding indices (r0/r1/r2) and dimensions (r3/r4/r5)
      // before the MATMUL instruction.
      case NPU_OP_LI:
        vm.regs[rd] = imm16;
        break;

      // MATMUL rd, rs1, rs2 — f32 matrix multiply.
      //   vm.regs[rd]  = binding index for output matrix C (MxN)
      //   vm.regs[rs1] = binding index for input  matrix A (MxK)
      //   vm.regs[rs2] = binding index for input  matrix B (KxN)
      //   vm.regs[3]   = M, vm.regs[4] = N, vm.regs[5] = K
      case NPU_OP_MATMUL: {
        uint32_t out_idx = vm.regs[rd];
        uint32_t lhs_idx = vm.regs[rs1];
        uint32_t rhs_idx = vm.regs[rs2];
        uint32_t M = vm.regs[3];
        uint32_t N = vm.regs[4];
        uint32_t K = vm.regs[5];

        if (out_idx >= binding_count || lhs_idx >= binding_count ||
            rhs_idx >= binding_count) {
          return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "npu: MATMUL binding index out of range "
                                  "(out=%u lhs=%u rhs=%u count=%zu)",
                                  out_idx, lhs_idx, rhs_idx, binding_count);
        }
        const float* lhs = (const float*)bindings[lhs_idx].data;
        const float* rhs = (const float*)bindings[rhs_idx].data;
        float*       out = (float*)bindings[out_idx].data;

        if (!lhs || !rhs || !out) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "npu: MATMUL binding has NULL data");
        }
        npu_exec_matmul(lhs, rhs, out, M, N, K);
        break;
      }

      // RET — end of program.
      case NPU_OP_RET:
        return iree_ok_status();

      // Unknown opcode — compiler/runtime ISA mismatch.
      default:
        return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                "npu: unknown opcode 0x%02x at offset %zu",
                                opcode, (size_t)(pc - npu_code));
    }
    // suppress unused-variable warning for fields not used in every opcode
    (void)rs2;
  }

  return iree_ok_status();
}
