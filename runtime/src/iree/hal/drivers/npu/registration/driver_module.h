// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Registration entry point for the npu driver.  init.c calls
// iree_hal_npu_driver_module_register() at startup (when the driver is
// enabled) so that "--device=npu" becomes available process-wide.
// See registration/driver_module.c.

#ifndef IREE_HAL_DRIVERS_NPU_REGISTRATION_DRIVER_MODULE_H_
#define IREE_HAL_DRIVERS_NPU_REGISTRATION_DRIVER_MODULE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Registers the npu driver factory with the given registry.
// Call once at startup; idempotent per registry.
IREE_API_EXPORT iree_status_t iree_hal_npu_driver_module_register(
    iree_hal_driver_registry_t* registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_REGISTRATION_DRIVER_MODULE_H_
