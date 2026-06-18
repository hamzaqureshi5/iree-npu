// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Routes linalg.matmul dispatches to NPU (device 0) and all other
// dispatches to CPU (device 1).  This pass must run before
// MaterializeInterfaces.
//
// By the time this pass runs in the HAL configuration pipeline,
// stream.async.dispatch has already been lowered to stream.cmd.execute /
// stream.cmd.dispatch.  We therefore walk stream.cmd.execute ops, look at the
// stream.cmd.dispatch targets inside them, resolve the stream.executable, and
// check whether its inner module contains a linalg.matmul to decide which
// device gets the execute block.

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/HAL/Transforms/Passes.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::HAL {

#define GEN_PASS_DEF_TAGMATMULDISPATCHAFFINITYPASS
#include "iree/compiler/Dialect/HAL/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// --iree-hal-tag-matmul-dispatch-affinity
//===----------------------------------------------------------------------===//

struct TagMatmulDispatchAffinityPass
    : impl::TagMatmulDispatchAffinityPassBase<TagMatmulDispatchAffinityPass> {
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    MLIRContext *ctx = moduleOp.getContext();
    SymbolTable symbolTable(moduleOp);

    // Step 1: collect stream.executable symbol names whose inner module
    // contains a linalg.matmul.
    llvm::DenseSet<StringRef> matmulExecs;
    moduleOp.walk([&](IREE::Stream::ExecutableOp execOp) {
      execOp.getInnerModule().walk([&](linalg::MatmulOp) {
        matmulExecs.insert(execOp.getName());
        return WalkResult::interrupt();
      });
    });

    // Step 2: only apply when both @__device_0 and @__device_1 exist.
    // Single-device compilations have no @__device_1, and the pass would
    // produce invalid IR (undefined global) if it ran in that case.
    if (!symbolTable.lookup("__device_0") ||
        !symbolTable.lookup("__device_1"))
      return;

    auto device0 = IREE::HAL::DeviceAffinityAttr::get(
        ctx, FlatSymbolRefAttr::get(ctx, "__device_0"), /*queueMask=*/-1);
    auto device1 = IREE::HAL::DeviceAffinityAttr::get(
        ctx, FlatSymbolRefAttr::get(ctx, "__device_1"), /*queueMask=*/-1);

    moduleOp.walk([&](IREE::Stream::CmdExecuteOp executeOp) {
      bool hasMatmul = false;
      executeOp.walk([&](IREE::Stream::CmdDispatchOp dispatchOp) {
        for (Attribute target : dispatchOp.getEntryPoints()) {
          auto symRef = dyn_cast<SymbolRefAttr>(target);
          if (!symRef)
            continue;
          if (matmulExecs.contains(
                  symRef.getRootReference().getValue())) {
            hasMatmul = true;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      executeOp.setAffinityAttr(hasMatmul ? device0 : device1);
    });
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::HAL
