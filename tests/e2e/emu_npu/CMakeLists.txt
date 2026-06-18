################################################################################
# EmuNPU end-to-end check tests
#
# iree_check_single_backend_test_suite compiles each SRC for TARGET_BACKEND and
# runs it on DRIVER, comparing results via the check dialect.  These tests only
# build/run when both the emu_npu compiler backend and runtime driver are
# enabled (guarded below), since they need the full compile+run path.
################################################################################

if(IREE_TARGET_BACKEND_EMU_NPU AND IREE_HAL_DRIVER_EMU_NPU)

iree_check_single_backend_test_suite(
  NAME
    check_emu_npu
  SRCS
    "matmul.mlir"
  TARGET_BACKEND
    "emu_npu"
  DRIVER
    "emu_npu"
)

endif()

### BAZEL_TO_CMAKE_PRESERVES_ALL_CONTENT_BELOW_THIS_LINE ###
