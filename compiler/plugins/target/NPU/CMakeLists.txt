iree_add_all_subdirs()

iree_compiler_register_plugin(
  PLUGIN_ID
    hal_target_npu
  TARGET
    ::NPU
)

iree_cc_library(
  NAME
    NPU
  SRCS
    "NPUTarget.cpp"
  DEPS
    LLVMAnalysis
    LLVMCore
    LLVMMC
    LLVMNPUCodeGen
    LLVMNPUDesc
    LLVMNPUInfo
    LLVMPasses
    LLVMSupport
    LLVMTarget
    MLIRIR
    MLIRArithDialect
    MLIRLinalgDialect
    MLIRPass
    MLIRFuncDialect
    MLIRSupport
    iree::compiler::Dialect::HAL::IR
    iree::compiler::Dialect::HAL::Target
    iree::compiler::Dialect::TensorExt::IR
    iree::compiler::PluginAPI
    iree::compiler::Utils
    iree::base::internal::flatcc::building
    iree::schemas::npu_executable_def_c_fbs
  PUBLIC
)

### BAZEL_TO_CMAKE_PRESERVES_ALL_CONTENT_BELOW_THIS_LINE ###
