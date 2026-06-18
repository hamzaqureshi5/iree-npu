// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Device internal header.  The device's public create/options entry points are
// declared in api.h (so embedders only need that one header); this header just
// re-exports them for device.c and is the place to add device-internal
// declarations shared across the backend if the need arises.

#ifndef IREE_HAL_DRIVERS_NPU_DEVICE_H_
#define IREE_HAL_DRIVERS_NPU_DEVICE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/npu/api.h"  // device create/options declarations

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_DEVICE_H_
