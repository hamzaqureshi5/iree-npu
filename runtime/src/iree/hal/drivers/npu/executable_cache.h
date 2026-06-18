// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Executable cache: gates which binary formats this device can load (only
// "npu-npu-fb") and turns binaries into executables.  See executable_cache.c.

#ifndef IREE_HAL_DRIVERS_NPU_EXECUTABLE_CACHE_H_
#define IREE_HAL_DRIVERS_NPU_EXECUTABLE_CACHE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

iree_status_t iree_hal_npu_executable_cache_create(
    iree_string_view_t identifier, iree_allocator_t host_allocator,
    iree_hal_executable_cache_t** out_executable_cache);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_EXECUTABLE_CACHE_H_
