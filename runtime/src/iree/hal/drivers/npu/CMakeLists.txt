################################################################################
# NPU HAL Driver
#
# Builds the runtime backend that executes compiled matmul kernels on the C ISA
# simulator.  iree_add_all_subdirs() picks up registration/CMakeLists.txt which
# builds the registration library that init.c calls to register the driver.
#
# Only the public header (api.h) is exported via HDRS; everything else is
# internal to the library.  The DEPS list pulls in:
#   - iree::async + proactor_pool : real timeline semaphores
#   - iree::hal::utils::*         : queue emulation + file transfer helpers
#   - iree::schemas::npu_executable_def_c_fbs : generated FlatBuffer reader
#     for parsing the compiler-produced executable binary
################################################################################

iree_add_all_subdirs()

iree_cc_library(
  NAME
    npu
  HDRS
    "api.h"
  SRCS
    "channel.c"
    "channel.h"
    "command_buffer.c"
    "command_buffer.h"
    "device.c"
    "device.h"
    "driver.c"
    "driver.h"
    "npu_sim.c"
    "npu_sim.h"
    "npu_exec.cpp"
    "npu_exec.h"
    "event.c"
    "event.h"
    "executable.c"
    "executable.h"
    "executable_cache.c"
    "executable_cache.h"
    "semaphore.c"
    "semaphore.h"
  DEPS
    iree::async
    iree::async::util::proactor_pool
    iree::base
    iree::base::internal
    iree::hal
    iree::hal::utils::file_transfer
    iree::hal::utils::files
    iree::hal::utils::queue_emulation
    iree::hal::utils::queue_host_call_emulation
    iree::schemas::npu_executable_def_c_fbs
    NPUDriver
  PUBLIC
)

# npu_exec.cpp includes npu_driver.h from the llvm/tools/npu-sim tree.
# Must target the OBJECT library (.objects) where compilation actually happens.
target_include_directories(iree_hal_drivers_npu_npu.objects PRIVATE
    "${CMAKE_SOURCE_DIR}/third_party/llvm-project/llvm/tools/npu-sim")

# Unit test for the C ISA simulator (npu_sim.c).  Self-contained — exercises
# npu_execute() directly with hand-built instruction streams, no HAL stack.
iree_cc_test(
  NAME
    npu_sim_test
  SRCS
    "npu_sim_test.cc"
  DEPS
    ::npu
    iree::base
    iree::testing::gtest
    iree::testing::gtest_main
)

### BAZEL_TO_CMAKE_PRESERVES_ALL_CONTENT_BELOW_THIS_LINE ###
