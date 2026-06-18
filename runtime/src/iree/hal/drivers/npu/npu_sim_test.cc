// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU ISA Simulator unit test
// =============================================================================
//
// Exercises npu_execute() directly, without the HAL stack, using hand-built
// 32-bit NPU instruction words matching the encoding in NPUInstrFormats.td:
//
//   LI     (I-type): [31:26]=0x0B [25:21]=rd [20:16]=0 [15:0]=imm16
//   MATMUL (T-type): [31:26]=0x20 [25:21]=rd [20:16]=rs1 [15:11]=rs2 [10:0]=0
//   RET    (base):   [31:26]=0x1D [25:0]=0

#include "iree/hal/drivers/npu/npu_sim.h"

#include <cstring>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// ---------------------------------------------------------------------------
// Instruction encoding helpers (mirror NPUInstrFormats.td in C++)
// ---------------------------------------------------------------------------

static inline uint32_t npu_li(uint8_t rd, uint16_t imm) {
  return (NPU_OP_LI << 26u) | ((uint32_t)rd << 21u) | imm;
}

static inline uint32_t npu_matmul(uint8_t rd, uint8_t rs1, uint8_t rs2) {
  return (NPU_OP_MATMUL << 26u) | ((uint32_t)rd  << 21u)
                                 | ((uint32_t)rs1 << 16u)
                                 | ((uint32_t)rs2 << 11u);
}

static inline uint32_t npu_ret(void) {
  return (NPU_OP_RET << 26u);
}

// ---------------------------------------------------------------------------
// Helper: build a complete matmul program into a uint32_t array.
//
// Protocol (matches NPUTarget.cpp encodeMatmul):
//   r0 = out_binding, r1 = lhs_binding, r2 = rhs_binding
//   r3 = M,           r4 = N,           r5 = K
// ---------------------------------------------------------------------------
static void BuildMatmulProgram(uint32_t* prog, uint32_t M, uint32_t N,
                               uint32_t K, uint16_t lhs_b = 0,
                               uint16_t rhs_b = 1, uint16_t out_b = 2) {
  prog[0] = npu_li(0, out_b);
  prog[1] = npu_li(1, lhs_b);
  prog[2] = npu_li(2, rhs_b);
  prog[3] = npu_li(3, (uint16_t)M);
  prog[4] = npu_li(4, (uint16_t)N);
  prog[5] = npu_li(5, (uint16_t)K);
  prog[6] = npu_matmul(0, 1, 2);
  prog[7] = npu_ret();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// Verifies a 2x3 · 3x2 matmul produces the correct 2x2 result.
//
//   LHS = [[1, 2, 3],        RHS = [[ 7,  8],
//          [4, 5, 6]]               [ 9, 10],
//                                   [11, 12]]
//
//   OUT[0][0] = 1*7 + 2*9 + 3*11 = 58
//   OUT[0][1] = 1*8 + 2*10 + 3*12 = 64
//   OUT[1][0] = 4*7 + 5*9 + 6*11 = 139
//   OUT[1][1] = 4*8 + 5*10 + 6*12 = 154
TEST(NpuSimTest, MatmulProducesCorrectProduct) {
  float lhs[6] = {1, 2, 3, 4, 5, 6};
  float rhs[6] = {7, 8, 9, 10, 11, 12};
  float out[4] = {0, 0, 0, 0};

  uint32_t program[8];
  BuildMatmulProgram(program, /*M=*/2, /*N=*/2, /*K=*/3);

  npu_binding_t bindings[3] = {
      {lhs, sizeof(lhs)},
      {rhs, sizeof(rhs)},
      {out, sizeof(out)},
  };

  IREE_ASSERT_OK(npu_execute(reinterpret_cast<const uint8_t*>(program),
                                 sizeof(program), bindings,
                                 /*binding_count=*/3));

  EXPECT_FLOAT_EQ(out[0], 58.0f);
  EXPECT_FLOAT_EQ(out[1], 64.0f);
  EXPECT_FLOAT_EQ(out[2], 139.0f);
  EXPECT_FLOAT_EQ(out[3], 154.0f);
}

// A program that is just RET should succeed and touch nothing.
TEST(NpuSimTest, ReturnOnlyIsNoOp) {
  uint32_t program[1] = {npu_ret()};

  IREE_ASSERT_OK(npu_execute(reinterpret_cast<const uint8_t*>(program),
                                 sizeof(program), /*bindings=*/nullptr,
                                 /*binding_count=*/0));
}

// A binding index beyond the table must be rejected as OUT_OF_RANGE.
TEST(NpuSimTest, OutOfRangeBindingFails) {
  float buf[1] = {0};
  uint32_t program[8];
  // out_binding = 2, but only 1 binding provided below.
  BuildMatmulProgram(program, /*M=*/1, /*N=*/1, /*K=*/1);
  npu_binding_t bindings[1] = {{buf, sizeof(buf)}};

  
  iree_status_t status =
      npu_execute(reinterpret_cast<const uint8_t*>(program),
                      sizeof(program), bindings, /*binding_count=*/1);
  EXPECT_TRUE(iree_status_is_out_of_range(status));
  iree_status_ignore(status);
}

// An unrecognized opcode must be reported as UNIMPLEMENTED.
TEST(NpuSimTest, UnknownOpcodeFails) {
  // Opcode 0x3C in bits [31:26] — not LI/MATMUL/RET.
  uint32_t program[1] = {(0x3Cu << 26u)};

  iree_status_t status =
      npu_execute(reinterpret_cast<const uint8_t*>(program),
                      sizeof(program), /*bindings=*/nullptr,
                      /*binding_count=*/0);
  EXPECT_TRUE(iree_status_is_unimplemented(status));
  iree_status_ignore(status);
}

}  // namespace
