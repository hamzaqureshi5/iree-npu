// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// NPU timeline semaphore.  Backed by iree_async_semaphore_t (the same
// primitive local_sync uses) for real blocking signal/wait.  See semaphore.c.

#ifndef IREE_HAL_DRIVERS_NPU_SEMAPHORE_H_
#define IREE_HAL_DRIVERS_NPU_SEMAPHORE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Creates a timeline semaphore with the given initial value.
// |proactor| (obtained from the device's proactor pool) drives wait callbacks.
iree_status_t iree_hal_npu_semaphore_create(
    iree_async_proactor_t* proactor, iree_hal_queue_affinity_t queue_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_allocator_t host_allocator, iree_hal_semaphore_t** out_semaphore);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_SEMAPHORE_H_
