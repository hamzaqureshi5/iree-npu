// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Compiler Backend — matmul-only NPU target backed by the LLVM NPU target
// =============================================================================
//
// WHAT A COMPILER TARGET BACKEND IS IN IREE
// --------------------------------------------
// IREE's compiler is split into a device-agnostic front/middle end and
// per-device "target backends".  A target backend (an implementation of
// IREE::HAL::TargetBackend) is responsible for the final step of the pipeline:
// turning a device-specific MLIR "executable variant" into a serialized binary
// blob that the matching runtime HAL driver can load and run.
//
// This backend pairs with the runtime driver in
//   runtime/src/iree/hal/drivers/npu/
// The two communicate through:
//   1. A FORMAT STRING ("npu-npu-fb") that routes the binary to the right
//      runtime backend.
//   2. A FLATBUFFER SCHEMA (schemas/npu_executable_def.fbs) that defines the
//      binary's structure.
//   3. The INSTRUCTION ENCODING: 32-bit NPU ISA produced by the LLVM NPU
//      MCCodeEmitter (third_party/llvm-project/llvm/lib/Target/NPU/).
//
// THE NORMAL PIPELINE vs. OUR SHORTCUT
// --------------------------------------
// A typical backend (LLVMCPU, ROCM) runs a long `buildTranslationPassPipeline`
// that lowers linalg → loops → LLVM IR → machine code, then serializes the
// object code.
//
// NPU takes a SHORTCUT because our "ISA" is extremely high-level — a single
// MATMUL opcode already does what a whole matmul kernel would do.  So instead
// of lowering, we:
//   1. Leave the linalg.matmul UNTOUCHED (buildTranslationPassPipeline is a
//      no-op).
//   2. In serializeExecutable, walk the IR, find the linalg.matmul, read its
//      M/N/K dimensions, and emit a small program via the LLVM NPU
//      MCCodeEmitter: 6×LI (binding indices + dimensions) + MATMUL + RET.
//
// HOW TO EXTEND TO MORE OPS
// --------------------------
// To support, say, elementwise add:
//   1. Add an NPU_OP_* constant in npu_sim.h + a handler in npu_sim.c (runtime).
//   2. In serializeExecutable below, detect the new op (e.g. linalg.generic
//      with an add body) and emit the new instruction bytes.

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/Target/TargetRegistry.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/PluginAPI/Client.h"
#include "iree/compiler/Utils/FlatbufferUtils.h"
#include "iree/schemas/npu_executable_def_builder.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

//===----------------------------------------------------------------------===//
// NPUELFEmitter — compiles LLVM IR to a 32-bit NPU ELF object
//===----------------------------------------------------------------------===//
//
// Creates a full LLVM TargetMachine for the NPU target and uses the legacy
// PassManager + addPassesToEmitFile to produce an ELF object file in memory.
// This replaces the old MCCodeEmitter-only approach that hand-encoded a small
// binding-table program; the ELF output is loaded by the runtime via npu_exec.

struct NPUELFEmitter {
  const llvm::Target*                  TheTarget = nullptr;
  std::unique_ptr<llvm::TargetMachine> TM;
  llvm::Triple                         Triple;

  static std::unique_ptr<NPUELFEmitter> create(std::string &errMsg) {
    LLVMInitializeNPUTarget();
    LLVMInitializeNPUTargetInfo();
    LLVMInitializeNPUTargetMC();
    LLVMInitializeNPUAsmPrinter();

    llvm::Triple triple("npu-unknown-unknown");
    const llvm::Target *T =
        llvm::TargetRegistry::lookupTarget(triple, errMsg);
    if (!T) return nullptr;

    llvm::TargetOptions opts;
    std::unique_ptr<llvm::TargetMachine> TM(
        T->createTargetMachine(triple, /*CPU=*/"generic",
                               /*Features=*/"", opts,
                               /*RM=*/std::nullopt));
    if (!TM) { errMsg = "NPU: failed to create TargetMachine"; return nullptr; }

    auto emitter       = std::make_unique<NPUELFEmitter>();
    emitter->TheTarget = T;
    emitter->TM        = std::move(TM);
    emitter->Triple    = triple;
    return emitter;
  }

  // Build an LLVM IR module for one kernel, then emit it to ELF bytes.
  //
  // For matmul (binding convention: r0=lhs, r1=rhs, r2=output):
  //   define void @funcName(i32 %r0, i32 %r1, i32 %r2) {
  //     call void @npu.matmul(i32 %r2, i32 %r0, i32 %r1)   ; out,lhs,rhs
  //     ret void
  //   }
  //
  // For a stub (non-matmul entry point): just { ret void }.
  FailureOr<SmallVector<uint8_t>> buildELF(StringRef funcName,
                                            bool isMatmul) const {
    llvm::LLVMContext Ctx;
    auto M = std::make_unique<llvm::Module>(funcName, Ctx);
    M->setTargetTriple(Triple);
    M->setDataLayout(TM->createDataLayout());

    llvm::Type* I32Ty  = llvm::Type::getInt32Ty(Ctx);
    llvm::Type* VoidTy = llvm::Type::getVoidTy(Ctx);

    // All kernels take (i32 r0, i32 r1, i32 r2) — NPU device addresses.
    auto* FnTy = llvm::FunctionType::get(VoidTy, {I32Ty, I32Ty, I32Ty}, false);
    auto* Fn   = llvm::Function::Create(
        FnTy, llvm::Function::ExternalLinkage, funcName, M.get());

    auto*  BB  = llvm::BasicBlock::Create(Ctx, "entry", Fn);
    llvm::IRBuilder<> B(BB);

    if (isMatmul) {
      // Declare @npu.matmul(i32 out, i32 lhs, i32 rhs) -> void
      auto* MatmulFn = llvm::Function::Create(
          FnTy, llvm::Function::ExternalLinkage, "npu.matmul", M.get());
      auto it = Fn->arg_begin();
      llvm::Value* r0 = &*it++; // lhs
      llvm::Value* r1 = &*it++; // rhs
      llvm::Value* r2 = &*it;   // output
      // Call convention: @npu.matmul(output, lhs, rhs)
      B.CreateCall(FnTy, MatmulFn, {r2, r0, r1});
    }
    B.CreateRetVoid();

    // Emit to ELF via legacy PassManager (matches LLVMCPUTarget pattern).
    llvm::SmallVector<char, 0> buf;
    {
      llvm::raw_svector_ostream OS(buf);
      llvm::legacy::PassManager PM;
      PM.add(new llvm::TargetLibraryInfoWrapperPass(TM->getTargetTriple()));
      if (TM->addPassesToEmitFile(PM, OS, /*DwoOut=*/nullptr,
                                   llvm::CodeGenFileType::ObjectFile))
        return failure();
      PM.run(*M);
    }

    SmallVector<uint8_t> elf(buf.begin(), buf.end());
    return elf;
  }
};

// The format string identifying binaries this backend produces.
// MUST be byte-for-byte identical to the runtime side:
//   - device.c                IREE_HAL_NPU_EXECUTABLE_FORMAT
//   - executable_cache.c      IREE_HAL_NPU_EXECUTABLE_FORMAT
// IREE uses this string to match a compiled binary to the device that can run
// it (via the device's query_i64("hal.executable.format") response).
static constexpr char kNPUExecutableFormat[] = "npu-npu-fb";

//===----------------------------------------------------------------------===//
// NPUResolveWorkgroupCountPass
//===----------------------------------------------------------------------===//
//
// WHY THIS PASS EXISTS
// ---------------------
// Each hal.executable.export op carries a workgroup-count region whose body is
// the placeholder `iree_tensor_ext.dispatch.workgroup_count_from_slice`.  Real
// backends resolve this during codegen (deriving the grid from tiling loops),
// but our backend does no codegen.  If the placeholder survives, it gets
// inlined into the host module and the later HAL->VM conversion aborts because
// there is no VM lowering for that op.
//
// This tiny pass directly replaces the placeholder with a {1, 1, 1} grid —
// correct for our NPU, which runs the whole matmul in a single shot.
struct NPUResolveWorkgroupCountPass
    : public PassWrapper<NPUResolveWorkgroupCountPass,
                         OperationPass<IREE::HAL::ExecutableVariantOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NPUResolveWorkgroupCountPass)

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    IREE::HAL::ExecutableVariantOp variantOp = getOperation();

    SmallVector<IREE::TensorExt::DispatchWorkgroupCountFromSliceOp> sliceOps;
    variantOp.walk([&](IREE::TensorExt::DispatchWorkgroupCountFromSliceOp op) {
      sliceOps.push_back(op);
    });

    for (auto sliceOp : sliceOps) {
      OpBuilder builder(sliceOp);
      Value one = arith::ConstantIndexOp::create(builder, sliceOp.getLoc(), 1);
      SmallVector<Value> ones(sliceOp->getNumResults(), one);
      sliceOp->replaceAllUsesWith(ones);
      sliceOp->erase();
    }
  }
};

//===----------------------------------------------------------------------===//
// NPUTargetDevice
//===----------------------------------------------------------------------===//

class NPUTargetDevice final : public TargetDevice {
public:
  IREE::HAL::DeviceTargetAttr
  getDefaultDeviceTarget(MLIRContext *context,
                         const TargetRegistry &targetRegistry) const final {
    Builder b(context);
    auto deviceConfigAttr = b.getDictionaryAttr({});
    auto executableConfigAttr = b.getDictionaryAttr({});

    SmallVector<IREE::HAL::ExecutableTargetAttr> executableTargetAttrs;
    targetRegistry.getTargetBackend("npu")->getDefaultExecutableTargets(
        context, "npu", executableConfigAttr, executableTargetAttrs);

    return IREE::HAL::DeviceTargetAttr::get(context, b.getStringAttr("npu"),
                                            deviceConfigAttr,
                                            executableTargetAttrs);
  }
};

//===----------------------------------------------------------------------===//
// NPUTargetBackend
//===----------------------------------------------------------------------===//

class NPUTargetBackend final : public TargetBackend {
public:
  std::string getLegacyDefaultDeviceID() const final { return "npu"; }

  void getDefaultExecutableTargets(
      MLIRContext *context, StringRef deviceID, DictionaryAttr deviceConfigAttr,
      SmallVectorImpl<IREE::HAL::ExecutableTargetAttr> &executableTargetAttrs)
      const final {
    Builder b(context);
    executableTargetAttrs.push_back(b.getAttr<IREE::HAL::ExecutableTargetAttr>(
        b.getStringAttr("npu"), b.getStringAttr(kNPUExecutableFormat),
        b.getDictionaryAttr({})));
  }

  void getHostExecutableTargets(MLIRContext *context, StringRef deviceID,
                                DictionaryAttr deviceConfigAttr,
                                SmallVectorImpl<IREE::HAL::ExecutableTargetAttr>
                                    &executableTargetAttrs) const final {}

  void buildTranslationPassPipeline(IREE::HAL::ExecutableTargetAttr targetAttr,
                                    OpPassManager &passManager) final {
    passManager.addPass(std::make_unique<NPUResolveWorkgroupCountPass>());
  }

  LogicalResult serializeExecutable(const SerializationOptions &serOptions,
                                    IREE::HAL::ExecutableVariantOp variantOp,
                                    OpBuilder &executableBuilder) final {
    SmallVector<IREE::HAL::ExecutableExportOp> exportOps(
        variantOp.getBlock().getOps<IREE::HAL::ExecutableExportOp>());

    std::string emitterErr;
    auto emitter = NPUELFEmitter::create(emitterErr);
    if (!emitter)
      return variantOp.emitError()
             << "npu: failed to initialize ELF emitter: " << emitterErr;

    FlatbufferBuilder builder;
    iree_hal_npu_ExecutableDef_start_as_root(builder);

    SmallVector<iree_hal_npu_EntryPointDef_ref_t> entryPointRefs;
    entryPointRefs.reserve(exportOps.size());

    for (auto exportOp : exportOps) {
      StringRef funcName = exportOp.getName();

      auto funcOp =
          variantOp.getInnerModule().lookupSymbol<func::FuncOp>(funcName);
      if (!funcOp) {
        return exportOp.emitOpError()
               << "npu: could not find inner function @" << funcName;
      }

      linalg::MatmulOp matmulOp;
      funcOp.walk([&](linalg::MatmulOp op) {
        if (!matmulOp) matmulOp = op;
      });
      bool isMatmul = static_cast<bool>(matmulOp);

      // Emit an ELF object for this entry point.  For matmul kernels, the ELF
      // contains a call to @npu.matmul(r2, r0, r1) where r0–r2 are device
      // addresses passed by the runtime.  Non-matmul entry points get a
      // ret-only stub (the affinity pass routes them to CPU).
      auto elfOrErr = emitter->buildELF(funcName, isMatmul);
      if (failed(elfOrErr))
        return exportOp.emitOpError()
               << "npu: ELF emission failed for @" << funcName;

      SmallVector<uint8_t>& elfBytes = *elfOrErr;
      auto nameRef = builder.createString(funcName);
      auto npuCodeRef = flatbuffers_uint8_vec_create(
          builder, elfBytes.data(),
          static_cast<flatbuffers_uoffset_t>(elfBytes.size()));

      iree_hal_npu_EntryPointDef_start(builder);
      iree_hal_npu_EntryPointDef_name_add(builder, nameRef);
      iree_hal_npu_EntryPointDef_npu_code_add(builder, npuCodeRef);
      entryPointRefs.push_back(iree_hal_npu_EntryPointDef_end(builder));
    }

    auto entryPointsRef = builder.createOffsetVecDestructive(entryPointRefs);
    iree_hal_npu_ExecutableDef_entry_points_add(builder, entryPointsRef);
    iree_hal_npu_ExecutableDef_end_as_root(builder);

    auto binaryOp = IREE::HAL::ExecutableBinaryOp::create(
        executableBuilder, variantOp.getLoc(), variantOp.getSymName(),
        variantOp.getTarget().getFormat(),
        builder.getBufferAttr(executableBuilder.getContext()));
    binaryOp.setMimeTypeAttr(
        executableBuilder.getStringAttr("application/x-flatbuffers"));

    return success();
  }
};

//===----------------------------------------------------------------------===//
// Plugin registration
//===----------------------------------------------------------------------===//

struct NPUSession final
    : PluginSession<NPUSession, EmptyPluginOptions,
                    PluginActivationPolicy::DefaultActivated> {
  void populateHALTargetDevices(IREE::HAL::TargetDeviceList &targets) final {
    targets.add("npu", []() { return std::make_shared<NPUTargetDevice>(); });
  }

  void populateHALTargetBackends(IREE::HAL::TargetBackendList &targets) final {
    targets.add("npu", []() { return std::make_shared<NPUTargetBackend>(); });
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL

// The extern "C" registration entry point.  The CMake macro
// iree_compiler_register_plugin(PLUGIN_ID hal_target_npu ...) wires this
// symbol into the compiler so the plugin is discovered at startup.
extern "C" bool iree_register_compiler_plugin_hal_target_npu(
    mlir::iree_compiler::PluginRegistrar *registrar) {
  registrar->registerPlugin<mlir::iree_compiler::IREE::HAL::NPUSession>(
      "hal_target_npu");
  return true;
}
