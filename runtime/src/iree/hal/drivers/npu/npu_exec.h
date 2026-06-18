// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// iree_hal_npu_exec — C-callable wrapper over the NPU ELF driver
// =============================================================================
//
// Exposes the CUDA-style NPU driver API (npu_exec.cpp) to C callers (device.c).
// Opaque handle types hide all C++ implementation details.

#ifndef IREE_HAL_DRIVERS_NPU_EXEC_H_
#define IREE_HAL_DRIVERS_NPU_EXEC_H_

#include <stdint.h>
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// ── Opaque handles ────────────────────────────────────────────────────────

typedef struct iree_hal_npu_exec_device_t iree_hal_npu_exec_device_t;
typedef struct iree_hal_npu_exec_module_t iree_hal_npu_exec_module_t;
typedef struct iree_hal_npu_exec_fn_t     iree_hal_npu_exec_fn_t;

// NPU flat-memory device address (offset into the 1 MB NPU memory space).
typedef uint32_t iree_hal_npu_devptr_t;

// ── Device lifecycle ──────────────────────────────────────────────────────

// Allocate and initialize a logical NPU device (simulator state + heap).
iree_status_t iree_hal_npu_exec_device_create(
    iree_hal_npu_exec_device_t** out_device);

// Destroy a device and release all associated resources.
void iree_hal_npu_exec_device_destroy(iree_hal_npu_exec_device_t* device);

// ── Device memory management ──────────────────────────────────────────────

// Allocate |size| bytes in NPU address space; writes the address to |*out_ptr|.
iree_status_t iree_hal_npu_exec_malloc(iree_hal_npu_exec_device_t* device,
                                        iree_hal_npu_devptr_t* out_ptr,
                                        uint32_t size);

// Free a block previously returned by iree_hal_npu_exec_malloc.
void iree_hal_npu_exec_free(iree_hal_npu_exec_device_t* device,
                             iree_hal_npu_devptr_t ptr);

// Copy |size| bytes from host |src| into NPU memory at |dst|.
iree_status_t iree_hal_npu_exec_htod(iree_hal_npu_exec_device_t* device,
                                      iree_hal_npu_devptr_t dst,
                                      const void* src, uint32_t size);

// Copy |size| bytes from NPU memory at |src| to host |dst|.
iree_status_t iree_hal_npu_exec_dtoh(iree_hal_npu_exec_device_t* device,
                                      void* dst,
                                      iree_hal_npu_devptr_t src,
                                      uint32_t size);

// ── ELF module loading ────────────────────────────────────────────────────

// Load an ELF object (produced by llc -march=npu -filetype=obj) from a
// host buffer into the device's code region.
iree_status_t iree_hal_npu_exec_module_load(
    iree_hal_npu_exec_device_t* device,
    iree_hal_npu_exec_module_t** out_module,
    const void* elf_data, iree_host_size_t elf_size);

// Unload a module (does NOT free data buffers allocated after load).
void iree_hal_npu_exec_module_unload(iree_hal_npu_exec_module_t* module);

// Resolve a function symbol by null-terminated name.
// |name| must be non-null; FlatBuffer strings are null-terminated.
iree_status_t iree_hal_npu_exec_get_function(
    iree_hal_npu_exec_module_t* module,
    iree_hal_npu_exec_fn_t** out_fn,
    const char* name);

// ── Kernel launch ─────────────────────────────────────────────────────────

// Launch |fn| with up to four NPU device addresses as arguments (r0–r3).
// Blocks until the kernel completes (synchronous simulator).
iree_status_t iree_hal_npu_exec_launch(iree_hal_npu_exec_fn_t* fn,
                                        iree_hal_npu_devptr_t r0,
                                        iree_hal_npu_devptr_t r1,
                                        iree_hal_npu_devptr_t r2,
                                        iree_hal_npu_devptr_t r3);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_EXEC_H_
