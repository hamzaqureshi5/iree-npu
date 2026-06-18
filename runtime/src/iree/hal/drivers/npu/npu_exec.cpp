// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// iree_hal_npu_exec — thin C wrapper over the NPU Driver API (libNPUDriver)
// =============================================================================
//
// This file is the boundary between IREE's C runtime (device.c) and the NPU
// driver library (libNPUDriver.a) that lives in llvm/tools/npu-sim/.
//
// The relationship mirrors the CUDA HAL driver:
//
//   libcuda.so    → NPU equivalent → libNPUDriver.a
//   IREE cuda/    → NPU equivalent → IREE hal/drivers/npu/
//
// All ELF loading, heap management, and simulation are inside libNPUDriver.
// This file only adapts the NPUResult error codes to iree_status_t and hides
// the C++ types behind opaque C handles so that device.c stays plain C99.

#include "npu_exec.h"
#include "npu_driver.h"  // from llvm/tools/npu-sim/ via NPUDriver CMake target

// ── Opaque wrapper structs ────────────────────────────────────────────────
//
// The public npu_exec.h forward-declares these as incomplete types so C code
// can pass them as pointers without seeing any C++ internals.

struct iree_hal_npu_exec_device_t {
  NPUDevice dev;  // NPUDevice = NPUDevice_* (opaque CUDA-style handle)
};

struct iree_hal_npu_exec_module_t {
  NPUModule mod;  // NPUModule = NPUModule_*
};

struct iree_hal_npu_exec_fn_t {
  NPUFunction fn; // NPUFunction = NPUFunction_*
};

// ── Error translation ─────────────────────────────────────────────────────

static iree_status_t npu_result_to_iree_status(NPUResult r, const char* op) {
  switch (r) {
  case NPU_SUCCESS:             return iree_ok_status();
  case NPU_ERROR_INVALID_VALUE: return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                                         "npu: %s: invalid value", op);
  case NPU_ERROR_OUT_OF_MEMORY: return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                                         "npu: %s: out of memory", op);
  case NPU_ERROR_BAD_MODULE:    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                                         "npu: %s: bad ELF module", op);
  case NPU_ERROR_NOT_FOUND:     return iree_make_status(IREE_STATUS_NOT_FOUND,
                                                         "npu: %s: symbol not found", op);
  case NPU_ERROR_LAUNCH_FAILED: return iree_make_status(IREE_STATUS_INTERNAL,
                                                         "npu: %s: kernel launch failed", op);
  case NPU_ERROR_TIMEOUT:       return iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED,
                                                         "npu: %s: kernel timeout", op);
  }
  return iree_make_status(IREE_STATUS_UNKNOWN, "npu: %s: unknown error %d", op, (int)r);
}

#define NPU_CHECK(call) \
  do { \
    NPUResult _r = (call); \
    if (_r != NPU_SUCCESS) return npu_result_to_iree_status(_r, #call); \
  } while (0)

// ── Device lifecycle ──────────────────────────────────────────────────────

iree_status_t iree_hal_npu_exec_device_create(
    iree_hal_npu_exec_device_t** out_device) {
  if (!out_device) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  NPU_CHECK(npuInit());
  auto* w = new iree_hal_npu_exec_device_t;
  NPUResult r = npuDeviceCreate(&w->dev);
  if (r != NPU_SUCCESS) {
    delete w;
    return npu_result_to_iree_status(r, "npuDeviceCreate");
  }
  *out_device = w;
  return iree_ok_status();
}

void iree_hal_npu_exec_device_destroy(iree_hal_npu_exec_device_t* device) {
  if (!device) return;
  npuDeviceDestroy(device->dev);
  delete device;
}

// ── Device memory management ──────────────────────────────────────────────

iree_status_t iree_hal_npu_exec_malloc(iree_hal_npu_exec_device_t* device,
                                        iree_hal_npu_devptr_t* out_ptr,
                                        uint32_t size) {
  if (!device || !out_ptr) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  NPU_CHECK(npuMalloc(device->dev, out_ptr, size));
  return iree_ok_status();
}

void iree_hal_npu_exec_free(iree_hal_npu_exec_device_t* device,
                             iree_hal_npu_devptr_t ptr) {
  if (device && ptr) npuFree(device->dev, ptr);
}

iree_status_t iree_hal_npu_exec_htod(iree_hal_npu_exec_device_t* device,
                                      iree_hal_npu_devptr_t dst,
                                      const void* src, uint32_t size) {
  if (!device || !src) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  NPU_CHECK(npuMemcpyHtoD(device->dev, dst, src, size));
  return iree_ok_status();
}

iree_status_t iree_hal_npu_exec_dtoh(iree_hal_npu_exec_device_t* device,
                                      void* dst,
                                      iree_hal_npu_devptr_t src,
                                      uint32_t size) {
  if (!device || !dst) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  NPU_CHECK(npuMemcpyDtoH(device->dev, dst, src, size));
  return iree_ok_status();
}

// ── ELF module loading ────────────────────────────────────────────────────

iree_status_t iree_hal_npu_exec_module_load(
    iree_hal_npu_exec_device_t* device,
    iree_hal_npu_exec_module_t** out_module,
    const void* elf_data, iree_host_size_t elf_size) {
  if (!device || !out_module || !elf_data || !elf_size)
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  auto* w = new iree_hal_npu_exec_module_t;
  NPUResult r = npuModuleLoadData(device->dev, &w->mod, elf_data,
                                   static_cast<uint32_t>(elf_size));
  if (r != NPU_SUCCESS) {
    delete w;
    return npu_result_to_iree_status(r, "npuModuleLoadData");
  }
  *out_module = w;
  return iree_ok_status();
}

void iree_hal_npu_exec_module_unload(iree_hal_npu_exec_module_t* module) {
  if (!module) return;
  npuModuleUnload(module->mod);
  delete module;
}

iree_status_t iree_hal_npu_exec_get_function(
    iree_hal_npu_exec_module_t* module,
    iree_hal_npu_exec_fn_t** out_fn,
    const char* name) {
  if (!module || !out_fn || !name)
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  auto* w = new iree_hal_npu_exec_fn_t;
  NPUResult r = npuModuleGetFunction(module->mod, &w->fn, name);
  if (r != NPU_SUCCESS) {
    delete w;
    return npu_result_to_iree_status(r, "npuModuleGetFunction");
  }
  *out_fn = w;
  return iree_ok_status();
}

// ── Kernel launch ─────────────────────────────────────────────────────────

iree_status_t iree_hal_npu_exec_launch(iree_hal_npu_exec_fn_t* fn,
                                        iree_hal_npu_devptr_t r0,
                                        iree_hal_npu_devptr_t r1,
                                        iree_hal_npu_devptr_t r2,
                                        iree_hal_npu_devptr_t r3) {
  if (!fn) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "");
  NPU_CHECK(npuLaunchKernel(fn->fn, r0, r1, r2, r3));
  return iree_ok_status();
}
