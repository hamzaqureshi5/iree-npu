// =============================================================================
// Partition test: matmul → EmuNPU, elementwise → CPU
// =============================================================================
//
// This file has two functions:
//   matmul_on_npu   — contains linalg.matmul  → TagMatmulDispatchAffinity
//                     routes its dispatch to device 0 (EmuNPU)
//   add_on_cpu      — contains linalg.add     → routed to device 1 (llvm-cpu)
//
// Expected output when run:
//   "[emu_npu] matmul triggered" appears exactly once (from matmul_on_npu)
//   "[emu_npu] matmul triggered" does NOT appear for add_on_cpu
//   Both functions report [PASSED]

// ---------------------------------------------------------------------------
// Function 1: matmul  →  EmuNPU
//   LHS = [[1, 2, 3],       RHS = [[ 7,  8],
//          [4, 5, 6]]              [ 9, 10],
//                                  [11, 12]]
//   OUT = [[ 58,  64],
//          [139, 154]]
// ---------------------------------------------------------------------------
func.func @matmul_on_npu() {
  %lhs = util.unfoldable_constant dense<[[1.0, 2.0, 3.0],
                                         [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[ 7.0,  8.0],
                                         [ 9.0, 10.0],
                                         [11.0, 12.0]]> : tensor<3x2xf32>
  %init = tensor.empty() : tensor<2x2xf32>
  %zero = arith.constant 0.0 : f32
  %fill = linalg.fill ins(%zero : f32) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  %result = linalg.matmul
    ins(%lhs, %rhs : tensor<2x3xf32>, tensor<3x2xf32>)
    outs(%fill : tensor<2x2xf32>) -> tensor<2x2xf32>
  check.expect_almost_eq_const(
    %result,
    dense<[[58.0, 64.0], [139.0, 154.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  return
}

// ---------------------------------------------------------------------------
// Function 2: elementwise add  →  CPU (llvm-cpu / local-sync)
//   A = [1, 2, 3, 4]   B = [10, 20, 30, 40]
//   C = [11, 22, 33, 44]
// ---------------------------------------------------------------------------
func.func @add_on_cpu() {
  %a = util.unfoldable_constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %b = util.unfoldable_constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
  %init = tensor.empty() : tensor<4xf32>
  %result = linalg.add
    ins(%a, %b : tensor<4xf32>, tensor<4xf32>)
    outs(%init : tensor<4xf32>) -> tensor<4xf32>
  check.expect_almost_eq_const(
    %result,
    dense<[11.0, 22.0, 33.0, 44.0]> : tensor<4xf32>) : tensor<4xf32>
  return
}
