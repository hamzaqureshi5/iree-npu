// =============================================================================
// EmuNPU end-to-end matmul check test
// =============================================================================
//
// WHAT THIS TESTS
// ----------------
// The full path: compile a linalg.matmul to the emu_npu backend, run it on the
// emu_npu HAL driver, and verify the numerical result with check.expect_*.
// This exercises everything together — compiler serialization, FlatBuffer
// parse, command-buffer record/replay, and the C ISA simulator's matmul.
//
// HOW IT IS RUN
// --------------
// Registered via iree_check_single_backend_test_suite in CMakeLists.txt with
// TARGET_BACKEND "emu_npu" and DRIVER "emu_npu".  The check framework compiles
// this module, runs each func on the device, and compares against the expected
// constants.
//
// NOTE ON THE FILL
// -----------------
// linalg.matmul requires an initialized output; we use linalg.fill with 0.
// At runtime our backend only emits a MATMUL instruction (the fill is ignored),
// but the simulator zero-initializes the output buffer itself, so the result is
// still correct.

// 2x3 · 3x2 = 2x2
//
//   LHS = [[1, 2, 3],        RHS = [[ 7,  8],
//          [4, 5, 6]]               [ 9, 10],
//                                   [11, 12]]
//   OUT = [[ 58,  64],
//          [139, 154]]
func.func @matmul_2x3x2() {
  %lhs = util.unfoldable_constant dense<[[1.0, 2.0, 3.0],
                                         [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[7.0, 8.0],
                                         [9.0, 10.0],
                                         [11.0, 12.0]]> : tensor<3x2xf32>
  %init = tensor.empty() : tensor<2x2xf32>
  %zero = arith.constant 0.0 : f32
  %fill = linalg.fill ins(%zero : f32) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  %matmul = linalg.matmul
    ins(%lhs, %rhs : tensor<2x3xf32>, tensor<3x2xf32>)
    outs(%fill : tensor<2x2xf32>) -> tensor<2x2xf32>
  check.expect_almost_eq_const(
    %matmul,
    dense<[[58.0, 64.0], [139.0, 154.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  return
}
