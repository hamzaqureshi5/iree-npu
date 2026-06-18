// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Command Buffer interface
// =============================================================================
//
// Declares the record-then-replay command buffer.  command_buffer.c records
// dispatches into a flat array; device.c queue_execute() reads that array back
// via iree_hal_npu_command_buffer_dispatches() and runs each one through
// the C ISA simulator.  See command_buffer.c for the full design discussion.

#ifndef IREE_HAL_DRIVERS_NPU_COMMAND_BUFFER_H_
#define IREE_HAL_DRIVERS_NPU_COMMAND_BUFFER_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fixed capacities — chosen to avoid dynamic allocation during recording.
// MAX_DISPATCHES bounds how many dispatch() calls one command buffer can hold;
// MAX_BINDINGS_PER_DISPATCH bounds buffers per dispatch (matmul needs 3:
// lhs, rhs, out).  Bump these if a workload needs more.
#define IREE_HAL_NPU_MAX_DISPATCHES 64
#define IREE_HAL_NPU_MAX_BINDINGS_PER_DISPATCH 8

// Maximum bytes a recorded fill pattern may hold (matches IREE's max).
#define IREE_HAL_NPU_MAX_FILL_PATTERN 16

// Kinds of command we record.  NPU replays these in order at queue_execute.
typedef enum iree_hal_npu_cmd_type_e {
  IREE_HAL_NPU_CMD_DISPATCH = 0,  // run a kernel (matmul)
  IREE_HAL_NPU_CMD_COPY,          // buffer -> buffer copy
  IREE_HAL_NPU_CMD_FILL,          // fill a buffer region with a pattern
} iree_hal_npu_cmd_type_t;

// A recorded dispatch (kernel invocation).
//
// We store the raw iree_hal_buffer_ref_t for each binding rather than a
// resolved buffer pointer.  A buffer_ref's `buffer` may be NULL for an INDIRECT
// binding, in which case `buffer_slot` indexes into the binding table supplied
// at execution time (queue_execute's binding_table parameter).  The IREE
// stream->HAL lowering uses indirect bindings by default, so we must resolve
// them at execute time via iree_hal_buffer_binding_table_resolve_ref().
//
// By convention binding[count-1] is the output and the rest are inputs.
typedef struct iree_hal_npu_dispatch_cmd_t {
  iree_hal_executable_t* executable;  // retained; holds the npu_code bytes
  uint32_t export_ordinal;            // which entry point inside the executable
  iree_host_size_t binding_count;     // number of valid `bindings` entries
  iree_hal_buffer_ref_t bindings[IREE_HAL_NPU_MAX_BINDINGS_PER_DISPATCH];
} iree_hal_npu_dispatch_cmd_t;

// A recorded buffer-to-buffer copy.  Both refs may be direct or indirect.
typedef struct iree_hal_npu_copy_cmd_t {
  iree_hal_buffer_ref_t source;
  iree_hal_buffer_ref_t target;
} iree_hal_npu_copy_cmd_t;

// A recorded fill of a buffer region with a repeating pattern.
typedef struct iree_hal_npu_fill_cmd_t {
  iree_hal_buffer_ref_t target;
  uint8_t pattern[IREE_HAL_NPU_MAX_FILL_PATTERN];
  iree_host_size_t pattern_length;
} iree_hal_npu_fill_cmd_t;

// A tagged union over all recordable command kinds.  Any direct (non-NULL)
// buffer in the contained refs is retained while recorded.
typedef struct iree_hal_npu_cmd_t {
  iree_hal_npu_cmd_type_t type;
  union {
    iree_hal_npu_dispatch_cmd_t dispatch;
    iree_hal_npu_copy_cmd_t copy;
    iree_hal_npu_fill_cmd_t fill;
  };
} iree_hal_npu_cmd_t;

iree_status_t iree_hal_npu_command_buffer_create(
    iree_hal_allocator_t* device_allocator,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity,
    iree_host_size_t binding_capacity, iree_allocator_t host_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

bool iree_hal_npu_command_buffer_isa(
    iree_hal_command_buffer_t* command_buffer);

// Returns the recorded command array and count for in-order execution.
const iree_hal_npu_cmd_t* iree_hal_npu_command_buffer_commands(
    iree_hal_command_buffer_t* command_buffer,
    iree_host_size_t* out_command_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_NPU_COMMAND_BUFFER_H_
