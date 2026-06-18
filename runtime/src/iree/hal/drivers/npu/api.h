// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Public API
// =============================================================================
//
// This is the public surface of the npu runtime backend — the only header
// that external code (the registration module, embedders, tests) needs to
// include.  It declares how to create the driver and device, plus their option
// structs.
//
// USAGE FLOW (for an embedder using npu directly without the registry):
//   iree_hal_npu_driver_options_t opts;
//   iree_hal_npu_driver_options_initialize(&opts);
//   iree_hal_driver_t* driver;
//   iree_hal_npu_driver_create(IREE_SV("npu"), &opts, alloc, &driver);
//   // then driver->query_available_devices / create_device_by_id ...
//
// Most users never call these directly — they go through the driver registry
// (registration/driver_module.c) via "--device=npu".

#ifndef IREE_HAL_DRIVERS_NPU_API_H_
#define IREE_HAL_DRIVERS_NPU_API_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_npu_device_t
//===----------------------------------------------------------------------===//

// Per-device configuration.  Currently empty (the `reserved` field exists only
// so the struct is non-zero-sized and ABI-stable).  Add real knobs here later —
// e.g. simulated memory size, latency model, number of compute lanes.
typedef struct iree_hal_npu_device_options_t {
  int reserved;
} iree_hal_npu_device_options_t;

IREE_API_EXPORT void iree_hal_npu_device_options_initialize(
    iree_hal_npu_device_options_t* out_options);

IREE_API_EXPORT iree_status_t iree_hal_npu_device_create(
    iree_string_view_t identifier,
    const iree_hal_npu_device_options_t* options,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device);

//===----------------------------------------------------------------------===//
// iree_hal_npu_driver_t
//===----------------------------------------------------------------------===//

// Per-driver configuration.  Holds the default device options applied to any
// device the driver creates (the driver passes these down to device_create).
typedef struct iree_hal_npu_driver_options_t {
  iree_hal_npu_device_options_t default_device_options;
} iree_hal_npu_driver_options_t;

IREE_API_EXPORT void iree_hal_npu_driver_options_initialize(
    iree_hal_npu_driver_options_t* out_options);

IREE_API_EXPORT iree_status_t iree_hal_npu_driver_create(
    iree_string_view_t identifier,
    const iree_hal_npu_driver_options_t* options,
    iree_allocator_t host_allocator, iree_hal_driver_t** out_driver);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVERS_NPU_API_H_
