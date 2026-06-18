################################################################################
# NPU HAL Driver Registration
################################################################################

iree_cc_library(
  NAME
    registration
  HDRS
    "driver_module.h"
  SRCS
    "driver_module.c"
  DEPS
    iree::base
    iree::hal
    iree::hal::drivers::npu
  DEFINES
    "IREE_HAVE_HAL_NPU_DRIVER_MODULE=1"
  PUBLIC
)

### BAZEL_TO_CMAKE_PRESERVES_ALL_CONTENT_BELOW_THIS_LINE ###
