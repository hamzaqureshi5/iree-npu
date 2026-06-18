// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Executable interface
// =============================================================================
//
// Declares the loaded executable and its entry-point descriptor.  executable.c
// parses the compiler-produced FlatBuffer into an array of these descriptors;
// device.c looks one up per dispatch and hands its npu_code to the simulator.
// See executable.c for the zero-copy parsing design.

#ifndef IREE_HAL_DRIVERS_NPU_EXECUTABLE_H_
#define IREE_HAL_DRIVERS_NPU_EXECUTABLE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// One exported kernel.  The npu_code pointer is a ZERO-COPY reference into the
// executable's FlatBuffer backing store (valid for the executable's lifetime),
// not an owned copy — so this struct must not outlive its executable.
typedef struct iree_hal_npu_entry_point_t {
  iree_string_view_t name;          // entry point function name
  const uint8_t* npu_code;          // pointer to instruction bytes in FlatBuffer
  iree_host_size_t npu_code_length; // number of instruction bytes
} iree_hal_npu_entry_point_t;

iree_status_t iree_hal_npu_executable_create(
    const iree_hal_executable_params_t* executable_params,
    iree_allocator_t host_allocator, iree_hal_executable_t** out_executable);

// Returns the entry point info for |export_ordinal|, or NULL if out of range.
const iree_hal_npu_entry_point_t* iree_hal_npu_executable_entry_point(
    iree_hal_executable_t* executable,
    iree_hal_executable_function_t export_ordinal);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_EXECUTABLE_H_
