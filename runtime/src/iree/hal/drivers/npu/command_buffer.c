// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Command Buffer — record-then-replay dispatch recording
// =============================================================================
//
// WHAT A COMMAND BUFFER IS IN IREE
// ----------------------------------
// In IREE's HAL, a command buffer is a recording of GPU/NPU operations that
// are later submitted to a device queue.  Think of it like a display list in
// OpenGL or a command list in Direct3D 12.  The caller:
//   1. Creates a command buffer.
//   2. Calls begin() to start recording.
//   3. Records commands (dispatch, fill, copy, barriers ...).
//   4. Calls end() to finalize.
//   5. Submits via device->queue_execute() — which plays back the recording.
//
// WHY THIS SEPARATION?
// Recording and execution are decoupled so that:
//   - The same recording can be replayed multiple times (e.g. inference loop).
//   - The device can batch, reorder, or pipeline recorded commands.
//   - GPU backends can translate commands into GPU-specific submit buffers.
//
// OUR SIMPLIFIED MODEL
// ----------------------
// NPU only supports the DISPATCH command — recording a call to one entry
// point (one NPU "kernel") with a set of buffer bindings.  All other commands
// (fill, copy, barriers) are either UNIMPLEMENTED or no-ops.
//
// Dispatches are recorded into a flat array `dispatches[]` in the struct.
// When device.c calls queue_execute(), it inspects this array and runs each
// recorded dispatch through the C ISA simulator.
//
// WHY A FIXED-SIZE ARRAY (not a dynamic vector)?
// Simplicity — no heap reallocation needed during recording.  IREE workflows
// typically have a small, known number of dispatches per command buffer.
// IREE_HAL_NPU_MAX_DISPATCHES (64) covers all realistic matmul workloads.
// A production backend would allocate dynamically from an arena allocator.
//
// HOW TO EXTEND FOR FILL/COPY
// ----------------------------
// If you need fill or copy support:
//   1. Add a union type for the command kind (DISPATCH | FILL | COPY).
//   2. Store the kind in each recorded slot.
//   3. In device.c queue_execute(), branch on kind before calling the simulator.

#include "iree/hal/drivers/npu/command_buffer.h"

#include "iree/hal/drivers/npu/executable.h"

//===----------------------------------------------------------------------===//
// Internal struct definition
//===----------------------------------------------------------------------===//

// The command buffer contains:
//   - `base`            : HAL resource header (vtable pointer + ref count)
//   - `host_allocator`  : needed in destroy() to free `this`
//   - `commands[]`      : flat, ordered array of recorded commands (tagged
//                         union of dispatch/copy/fill)
//   - `command_count`   : how many entries in commands[] are valid
//
// Memory layout: the validation state (used by IREE_HAL_COMMAND_BUFFER_DEBUG)
// is appended after this struct at the address:
//   (uint8_t*)command_buffer + sizeof(iree_hal_npu_command_buffer_t)
// That is why create() computes alloc_size with the extra padding.
typedef struct iree_hal_npu_command_buffer_t {
  iree_hal_command_buffer_t base;
  iree_allocator_t host_allocator;

  iree_hal_npu_cmd_t commands[IREE_HAL_NPU_MAX_DISPATCHES];
  iree_host_size_t command_count;
} iree_hal_npu_command_buffer_t;

// Retain any direct (non-NULL) buffers referenced by a recorded command so they
// outlive recording.  Indirect bindings (NULL buffer) are owned by the binding
// table supplied at execute time and are not retained here.
static void iree_hal_npu_cmd_retain_buffers(
    const iree_hal_npu_cmd_t* cmd) {
  switch (cmd->type) {
    case IREE_HAL_NPU_CMD_DISPATCH:
      iree_hal_executable_retain(cmd->dispatch.executable);
      for (iree_host_size_t b = 0; b < cmd->dispatch.binding_count; ++b) {
        if (cmd->dispatch.bindings[b].buffer) {
          iree_hal_buffer_retain(cmd->dispatch.bindings[b].buffer);
        }
      }
      break;
    case IREE_HAL_NPU_CMD_COPY:
      if (cmd->copy.source.buffer) iree_hal_buffer_retain(cmd->copy.source.buffer);
      if (cmd->copy.target.buffer) iree_hal_buffer_retain(cmd->copy.target.buffer);
      break;
    case IREE_HAL_NPU_CMD_FILL:
      if (cmd->fill.target.buffer) iree_hal_buffer_retain(cmd->fill.target.buffer);
      break;
  }
}

// Mirror of the above: release everything retained by a recorded command.
static void iree_hal_npu_cmd_release_buffers(
    const iree_hal_npu_cmd_t* cmd) {
  switch (cmd->type) {
    case IREE_HAL_NPU_CMD_DISPATCH:
      iree_hal_executable_release(cmd->dispatch.executable);
      for (iree_host_size_t b = 0; b < cmd->dispatch.binding_count; ++b) {
        if (cmd->dispatch.bindings[b].buffer) {
          iree_hal_buffer_release(cmd->dispatch.bindings[b].buffer);
        }
      }
      break;
    case IREE_HAL_NPU_CMD_COPY:
      if (cmd->copy.source.buffer) iree_hal_buffer_release(cmd->copy.source.buffer);
      if (cmd->copy.target.buffer) iree_hal_buffer_release(cmd->copy.target.buffer);
      break;
    case IREE_HAL_NPU_CMD_FILL:
      if (cmd->fill.target.buffer) iree_hal_buffer_release(cmd->fill.target.buffer);
      break;
  }
}

// Forward-declare the vtable so the cast helper can reference it.
static const iree_hal_command_buffer_vtable_t
    iree_hal_npu_command_buffer_vtable;

// IREE_HAL_ASSERT_TYPE checks that the vtable pointer inside `base_value`
// matches our vtable — this is IREE's version of a C-friendly dynamic_cast.
// It fires an assertion if someone passes us a command buffer from a different
// driver, which would be a programming error.
static iree_hal_npu_command_buffer_t*
iree_hal_npu_command_buffer_cast(
    iree_hal_command_buffer_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_npu_command_buffer_vtable);
  return (iree_hal_npu_command_buffer_t*)base_value;
}

//===----------------------------------------------------------------------===//
// Public API: create / type-check / dispatch-list accessor
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_npu_command_buffer_create(
    iree_hal_allocator_t* device_allocator,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity,
    iree_host_size_t binding_capacity, iree_allocator_t host_allocator,
    iree_hal_command_buffer_t** out_command_buffer) {
  IREE_ASSERT_ARGUMENT(out_command_buffer);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_command_buffer = NULL;

  iree_hal_npu_command_buffer_t* command_buffer = NULL;
  // Extra bytes after the struct hold the validation state used by
  // iree_hal_command_buffer_initialize() in debug builds.
  iree_host_size_t alloc_size =
      sizeof(*command_buffer) +
      iree_hal_command_buffer_validation_state_size(mode, binding_capacity);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, alloc_size,
                                (void**)&command_buffer));

  // iree_hal_command_buffer_initialize sets up the base HAL header:
  //   - attaches device_allocator for buffer lifetime extension
  //   - records the mode/categories so the debug layer can validate calls
  //   - stores the vtable pointer (used by ASSERT_TYPE above)
  iree_hal_command_buffer_initialize(
      device_allocator, mode, command_categories, queue_affinity,
      binding_capacity,
      (uint8_t*)command_buffer + sizeof(*command_buffer),  // validation state
      &iree_hal_npu_command_buffer_vtable, &command_buffer->base);
  command_buffer->host_allocator = host_allocator;
  command_buffer->command_count = 0;  // no commands recorded yet

  *out_command_buffer = &command_buffer->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// Returns true if this command buffer belongs to the npu driver.
// Used by device.c to safely cast before reading the dispatches[].
bool iree_hal_npu_command_buffer_isa(
    iree_hal_command_buffer_t* command_buffer) {
  return iree_hal_resource_is(&command_buffer->resource,
                              &iree_hal_npu_command_buffer_vtable);
}

// Returns a pointer to the recorded commands array and its count.
// Called by device.c queue_execute() to play back the recording in order.
const iree_hal_npu_cmd_t* iree_hal_npu_command_buffer_commands(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_host_size_t* out_command_count) {
  iree_hal_npu_command_buffer_t* command_buffer =
      iree_hal_npu_command_buffer_cast(base_command_buffer);
  *out_command_count = command_buffer->command_count;
  return command_buffer->commands;
}

// Releases every resource retained by all recorded commands and resets count.
static void iree_hal_npu_command_buffer_reset(
    iree_hal_npu_command_buffer_t* command_buffer) {
  for (iree_host_size_t i = 0; i < command_buffer->command_count; ++i) {
    iree_hal_npu_cmd_release_buffers(&command_buffer->commands[i]);
  }
  command_buffer->command_count = 0;
}

//===----------------------------------------------------------------------===//
// Lifecycle: begin / end / destroy
//===----------------------------------------------------------------------===//

// begin() is called before recording starts.  We reset the command list so the
// same command buffer can be recorded and submitted multiple times (the
// "reusable command buffer" pattern used in inference loops).
static iree_status_t iree_hal_npu_command_buffer_begin(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_npu_command_buffer_reset(
      iree_hal_npu_command_buffer_cast(base_command_buffer));
  return iree_ok_status();
}

// end() signals that recording is complete.  For our synchronous backend,
// there is nothing to finalize — the command list is already in memory.
// A GPU backend might flush a command stream to a GPU-visible buffer here.
static iree_status_t iree_hal_npu_command_buffer_end(
    iree_hal_command_buffer_t* base_command_buffer) {
  return iree_ok_status();
}

// destroy() is called when the ref count drops to zero.
// We must release every resource retained during recording.
static void iree_hal_npu_command_buffer_destroy(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_npu_command_buffer_t* command_buffer =
      iree_hal_npu_command_buffer_cast(base_command_buffer);
  iree_allocator_t host_allocator = command_buffer->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  // Release retained resources from all recorded commands.
  // IREE uses ref-counting: every retain() must be matched by a release().
  iree_hal_npu_command_buffer_reset(command_buffer);

  iree_allocator_free(host_allocator, command_buffer);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Debug group stubs (no-op)
//===----------------------------------------------------------------------===//

// Debug groups are optional labels for profiling / RenderDoc / Tracy.
// We don't support profiling yet so these are no-ops.
static iree_status_t iree_hal_npu_command_buffer_begin_debug_group(
    iree_hal_command_buffer_t* base_command_buffer, iree_string_view_t label,
    iree_hal_label_color_t label_color,
    const iree_hal_label_location_t* location) {
  return iree_ok_status();
}

static iree_status_t iree_hal_npu_command_buffer_end_debug_group(
    iree_hal_command_buffer_t* base_command_buffer) {
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Barriers (no-op for synchronous execution)
//===----------------------------------------------------------------------===//

// Execution barriers synchronize pipeline stages on GPUs where multiple stages
// run concurrently (e.g. vertex shader still running when fragment begins).
// NPU executes all dispatches sequentially, so there is no concurrency to
// synchronize — barriers are safe to ignore.
static iree_status_t iree_hal_npu_command_buffer_execution_barrier(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_execution_barrier_flags_t flags,
    iree_host_size_t memory_barrier_count,
    const iree_hal_memory_barrier_t* memory_barriers,
    iree_host_size_t buffer_barrier_count,
    const iree_hal_buffer_barrier_t* buffer_barriers) {
  return iree_ok_status();  // synchronous — no real pipelining to fence
}

//===----------------------------------------------------------------------===//
// Events (UNIMPLEMENTED stubs)
//===----------------------------------------------------------------------===//

// Events allow finer-grained inter-command synchronization than barriers.
// They are used by some IREE pipelines for stream forks/joins.
// Since NPU is single-threaded, events are unnecessary.
// Return UNIMPLEMENTED so callers know not to depend on them.
static iree_status_t iree_hal_npu_command_buffer_signal_event(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_event_t* event,
    iree_hal_execution_stage_t source_stage_mask) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: events not implemented");
}

static iree_status_t iree_hal_npu_command_buffer_reset_event(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_event_t* event,
    iree_hal_execution_stage_t source_stage_mask) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: events not implemented");
}

static iree_status_t iree_hal_npu_command_buffer_wait_events(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_host_size_t event_count, const iree_hal_event_t** events,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_host_size_t memory_barrier_count,
    const iree_hal_memory_barrier_t* memory_barriers,
    iree_host_size_t buffer_barrier_count,
    const iree_hal_buffer_barrier_t* buffer_barriers) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: events not implemented");
}

//===----------------------------------------------------------------------===//
// Buffer hints (no-op)
//===----------------------------------------------------------------------===//

// advise_buffer() is a hint (like madvise on Linux) — the caller tells us how
// a buffer will be used so we can optimize caching.  For simplicity, ignore it.
static iree_status_t iree_hal_npu_command_buffer_advise_buffer(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_buffer_ref_t buffer_ref, iree_hal_memory_advise_flags_t flags,
    uint64_t arg0, uint64_t arg1) {
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Command list append helper
//===----------------------------------------------------------------------===//

// Reserves the next slot in the command list, retains the command's buffers,
// and returns the stored copy.  Returns NULL (after setting *out_status) if the
// list is full.
static iree_hal_npu_cmd_t* iree_hal_npu_command_buffer_append(
    iree_hal_npu_command_buffer_t* command_buffer,
    const iree_hal_npu_cmd_t* cmd, iree_status_t* out_status) {
  if (command_buffer->command_count >= IREE_HAL_NPU_MAX_DISPATCHES) {
    *out_status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                   "npu: max command count %d exceeded",
                                   IREE_HAL_NPU_MAX_DISPATCHES);
    return NULL;
  }
  iree_hal_npu_cmd_t* slot =
      &command_buffer->commands[command_buffer->command_count++];
  *slot = *cmd;
  iree_hal_npu_cmd_retain_buffers(slot);
  *out_status = iree_ok_status();
  return slot;
}

//===----------------------------------------------------------------------===//
// Data movement — recorded into the command list and replayed in order
//===----------------------------------------------------------------------===//

// Records a fill.  The pattern (<= 16 bytes) is copied inline into the command.
static iree_status_t iree_hal_npu_command_buffer_fill_buffer(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_buffer_ref_t target_ref, const void* pattern,
    iree_host_size_t pattern_length, iree_hal_fill_flags_t flags) {
  iree_hal_npu_command_buffer_t* command_buffer =
      iree_hal_npu_command_buffer_cast(base_command_buffer);
  if (pattern_length > IREE_HAL_NPU_MAX_FILL_PATTERN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "npu: fill pattern too large (%zu > %d)",
                            pattern_length, IREE_HAL_NPU_MAX_FILL_PATTERN);
  }
  iree_hal_npu_cmd_t cmd;
  memset(&cmd, 0, sizeof(cmd));
  cmd.type = IREE_HAL_NPU_CMD_FILL;
  cmd.fill.target = target_ref;
  cmd.fill.pattern_length = pattern_length;
  memcpy(cmd.fill.pattern, pattern, pattern_length);
  iree_status_t status = iree_ok_status();
  iree_hal_npu_command_buffer_append(command_buffer, &cmd, &status);
  return status;
}

// update_buffer streams host data into a device buffer.  Supporting it would
// require copying the (potentially large) host source into the command; we
// leave it unimplemented as the compiler does not emit it for our matmul path.
static iree_status_t iree_hal_npu_command_buffer_update_buffer(
    iree_hal_command_buffer_t* base_command_buffer, const void* source_buffer,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
    iree_hal_update_flags_t flags) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: update_buffer not implemented in command buffer");
}

// Records a buffer-to-buffer copy.  Both refs may be direct or indirect.
static iree_status_t iree_hal_npu_command_buffer_copy_buffer(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_buffer_ref_t source_ref, iree_hal_buffer_ref_t target_ref,
    iree_hal_copy_flags_t flags) {
  iree_hal_npu_command_buffer_t* command_buffer =
      iree_hal_npu_command_buffer_cast(base_command_buffer);
  iree_hal_npu_cmd_t cmd;
  memset(&cmd, 0, sizeof(cmd));
  cmd.type = IREE_HAL_NPU_CMD_COPY;
  cmd.copy.source = source_ref;
  cmd.copy.target = target_ref;
  iree_status_t status = iree_ok_status();
  iree_hal_npu_command_buffer_append(command_buffer, &cmd, &status);
  return status;
}

//===----------------------------------------------------------------------===//
// Collectives (UNIMPLEMENTED)
//===----------------------------------------------------------------------===//

// Collective operations (all-reduce, broadcast, etc.) are used in multi-device
// / multi-host distributed training.  NPU is a single-device backend.
static iree_status_t iree_hal_npu_command_buffer_collective(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_channel_t* channel,
    iree_hal_collective_op_t op, uint32_t param, iree_hal_buffer_ref_t send_ref,
    iree_hal_buffer_ref_t recv_ref, iree_device_size_t element_count) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: collectives not implemented");
}

//===----------------------------------------------------------------------===//
// dispatch() — the key recording function
//===----------------------------------------------------------------------===//
//
// This is called once per kernel invocation during command buffer recording.
// We record everything we need to replay the dispatch later:
//   - the executable (has the npu_code bytes inside)
//   - the entry point ordinal (which kernel inside the executable)
//   - the buffer bindings (which buffers lhs/rhs/output point to)
//
// WHY RETAIN THE EXECUTABLE AND BUFFERS HERE?
// The caller may release the executable or buffer handles immediately after
// recording.  If we don't retain them, they could be freed before queue_execute
// runs.  We release them in begin() (on re-record) and destroy() (on free).
//
// HOW export_ordinal WORKS:
// `export_ordinal` is of type `iree_hal_executable_function_t` which is a
// STRUCT, not a plain integer.  We must use `iree_hal_executable_function_index()`
// to extract the uint32_t ordinal value, and later
// `iree_hal_executable_function_from_index()` to reconstruct the struct
// when passing it back to iree_hal_npu_executable_entry_point().
static iree_status_t iree_hal_npu_command_buffer_dispatch(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_executable_t* executable,
    iree_hal_executable_function_t export_ordinal,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags) {
  iree_hal_npu_command_buffer_t* command_buffer =
      iree_hal_npu_command_buffer_cast(base_command_buffer);

  if (bindings.count > IREE_HAL_NPU_MAX_BINDINGS_PER_DISPATCH) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "npu: too many bindings (%zu > %d)",
                            bindings.count,
                            IREE_HAL_NPU_MAX_BINDINGS_PER_DISPATCH);
  }

  iree_hal_npu_cmd_t cmd;
  memset(&cmd, 0, sizeof(cmd));
  cmd.type = IREE_HAL_NPU_CMD_DISPATCH;
  cmd.dispatch.executable = executable;
  cmd.dispatch.export_ordinal = iree_hal_executable_function_index(export_ordinal);
  cmd.dispatch.binding_count = bindings.count;
  for (iree_host_size_t i = 0; i < bindings.count; ++i) {
    cmd.dispatch.bindings[i] = bindings.values[i];
  }

  iree_status_t status = iree_ok_status();
  iree_hal_npu_command_buffer_append(command_buffer, &cmd, &status);
  return status;
}

//===----------------------------------------------------------------------===//
// vtable — the function pointer table that IREE uses to dispatch calls
//===----------------------------------------------------------------------===//
//
// Every HAL object (command buffer, device, executable, ...) exposes its
// functionality through a vtable of function pointers.  This is IREE's way of
// doing C-friendly virtual dispatch without C++.  The vtable is stored in the
// `resource` field at the top of every HAL struct and is verified by
// IREE_HAL_ASSERT_TYPE on every cast.
static const iree_hal_command_buffer_vtable_t
    iree_hal_npu_command_buffer_vtable = {
        .destroy = iree_hal_npu_command_buffer_destroy,
        .begin = iree_hal_npu_command_buffer_begin,
        .end = iree_hal_npu_command_buffer_end,
        .begin_debug_group =
            iree_hal_npu_command_buffer_begin_debug_group,
        .end_debug_group = iree_hal_npu_command_buffer_end_debug_group,
        .execution_barrier =
            iree_hal_npu_command_buffer_execution_barrier,
        .signal_event = iree_hal_npu_command_buffer_signal_event,
        .reset_event = iree_hal_npu_command_buffer_reset_event,
        .wait_events = iree_hal_npu_command_buffer_wait_events,
        .advise_buffer = iree_hal_npu_command_buffer_advise_buffer,
        .fill_buffer = iree_hal_npu_command_buffer_fill_buffer,
        .update_buffer = iree_hal_npu_command_buffer_update_buffer,
        .copy_buffer = iree_hal_npu_command_buffer_copy_buffer,
        .collective = iree_hal_npu_command_buffer_collective,
        .dispatch = iree_hal_npu_command_buffer_dispatch,
};
