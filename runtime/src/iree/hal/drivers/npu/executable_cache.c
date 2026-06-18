// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Executable Cache — format gating and executable loading
// =============================================================================
//
// WHAT AN EXECUTABLE CACHE IS IN IREE
// --------------------------------------
// The executable cache is a middle layer between the VM (which has raw binary
// data) and the executable object (which is parsed and ready to dispatch).
// Its two key responsibilities are:
//
//   1. `can_prepare_format()` — tells the VM which binary formats this device
//      understands.  The VM may have multiple formats available (e.g. both
//      npu FlatBuffer and a generic LLVM-CPU binary) and will ask each
//      device's cache to pick the right one.
//
//   2. `prepare_executable()` — does the actual loading: parse, JIT-compile,
//      upload to device memory, etc.  We simply call executable_create() to
//      parse the FlatBuffer.
//
// WHY A SEPARATE CACHE LAYER?
// Real backends (CUDA, Vulkan) use the cache to:
//   - Avoid recompiling the same binary if it's used multiple times.
//   - Store PTX/SPIR-V pipelines that are expensive to create.
// NPU doesn't need real caching — FlatBuffer parsing is O(n) on the
// entry-point count and negligibly fast.  The cache object here is just a
// minimal passthrough.
//
// THE FORMAT STRING
// ------------------
// The format string "npu-npu-fb" is the identifier agreed upon between
// compiler and runtime.  It must be identical in:
//   - NPUTarget.cpp: the target attr's format field (getStringAttr)
//   - This file: IREE_HAL_NPU_EXECUTABLE_FORMAT
//   - device.c: the query_i64 "hal.executable.format" response
//
// IREE uses this string to route a binary from the compiler to the right
// runtime backend.  If it mismatches, the VM will fail to find a format it
// can load and report "no suitable executable format".

#include "iree/hal/drivers/npu/executable_cache.h"

#include "iree/hal/drivers/npu/executable.h"

// Must match the format string in NPUTarget.cpp and device.c.
#define IREE_HAL_NPU_EXECUTABLE_FORMAT "npu-npu-fb"

//===----------------------------------------------------------------------===//
// Internal struct
//===----------------------------------------------------------------------===//

// Minimal struct — we don't actually cache anything.
// A real backend would store a hash map from binary → compiled pipeline here.
typedef struct iree_hal_npu_executable_cache_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
} iree_hal_npu_executable_cache_t;

static const iree_hal_executable_cache_vtable_t
    iree_hal_npu_executable_cache_vtable;

static iree_hal_npu_executable_cache_t*
iree_hal_npu_executable_cache_cast(
    iree_hal_executable_cache_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value,
                       &iree_hal_npu_executable_cache_vtable);
  return (iree_hal_npu_executable_cache_t*)base_value;
}

//===----------------------------------------------------------------------===//
// Create / destroy
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_npu_executable_cache_create(
    iree_string_view_t identifier, iree_allocator_t host_allocator,
    iree_hal_executable_cache_t** out_executable_cache) {
  IREE_ASSERT_ARGUMENT(out_executable_cache);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_executable_cache = NULL;

  iree_hal_npu_executable_cache_t* executable_cache = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*executable_cache),
                                (void**)&executable_cache));
  iree_hal_resource_initialize(&iree_hal_npu_executable_cache_vtable,
                               &executable_cache->resource);
  executable_cache->host_allocator = host_allocator;

  *out_executable_cache =
      (iree_hal_executable_cache_t*)executable_cache;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_npu_executable_cache_destroy(
    iree_hal_executable_cache_t* base_executable_cache) {
  iree_hal_npu_executable_cache_t* executable_cache =
      iree_hal_npu_executable_cache_cast(base_executable_cache);
  iree_allocator_t host_allocator = executable_cache->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(host_allocator, executable_cache);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Format detection
//===----------------------------------------------------------------------===//

// We don't support auto-detecting the format from the raw bytes.
// If the VM has multiple format options, it should use the format string
// from the compiler-embedded target attr rather than inferring.
static iree_status_t iree_hal_npu_executable_cache_infer_format(
    iree_hal_executable_cache_t* base_executable_cache,
    iree_hal_executable_caching_mode_t caching_mode,
    iree_const_byte_span_t executable_data,
    iree_host_size_t executable_format_capacity, char* executable_format,
    iree_host_size_t* out_inferred_size) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: format inference not implemented");
}

// Returns true if and only if the format string matches our supported format.
// The VM calls this when deciding which device can load a given binary.
// Only return true for our exact format string — don't accept others.
static bool iree_hal_npu_executable_cache_can_prepare_format(
    iree_hal_executable_cache_t* base_executable_cache,
    iree_hal_executable_caching_mode_t caching_mode,
    iree_string_view_t executable_format) {
  return iree_string_view_equal(
      executable_format,
      iree_make_cstring_view(IREE_HAL_NPU_EXECUTABLE_FORMAT));
}

//===----------------------------------------------------------------------===//
// Loading (prepare)
//===----------------------------------------------------------------------===//

// This is where the actual work happens: parse the FlatBuffer and return a
// ready-to-dispatch executable.  In a real backend this would:
//   - Validate the binary's target architecture matches the current device.
//   - Compile SPIR-V to device-specific code (Vulkan pipeline).
//   - Upload CUBIN to GPU memory (CUDA).
// For us, FlatBuffer parsing is sufficient — the npu_code bytes are already
// in the format the C simulator understands.
static iree_status_t iree_hal_npu_executable_cache_prepare_executable(
    iree_hal_executable_cache_t* base_executable_cache,
    const iree_hal_executable_params_t* executable_params,
    iree_hal_executable_t** out_executable) {
  iree_hal_npu_executable_cache_t* executable_cache =
      iree_hal_npu_executable_cache_cast(base_executable_cache);
  return iree_hal_npu_executable_create(
      executable_params, executable_cache->host_allocator, out_executable);
}

//===----------------------------------------------------------------------===//
// vtable
//===----------------------------------------------------------------------===//

static const iree_hal_executable_cache_vtable_t
    iree_hal_npu_executable_cache_vtable = {
        .destroy = iree_hal_npu_executable_cache_destroy,
        .infer_format = iree_hal_npu_executable_cache_infer_format,
        .can_prepare_format =
            iree_hal_npu_executable_cache_can_prepare_format,
        .prepare_executable =
            iree_hal_npu_executable_cache_prepare_executable,
};
