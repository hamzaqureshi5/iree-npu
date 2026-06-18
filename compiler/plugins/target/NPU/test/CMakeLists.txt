################################################################################
# NPU Compiler Backend lit tests
#
# iree_lit_test_suite runs each .mlir SRC as a FileCheck test using the tools
# listed in TOOLS (here iree-opt + FileCheck).  Picked up automatically by the
# iree_add_all_subdirs() call in the parent CMakeLists.txt.
################################################################################

iree_lit_test_suite(
  NAME
    lit
  SRCS
    "matmul.mlir"
  TOOLS
    FileCheck
    iree-opt
)

### BAZEL_TO_CMAKE_PRESERVES_ALL_CONTENT_BELOW_THIS_LINE ###
