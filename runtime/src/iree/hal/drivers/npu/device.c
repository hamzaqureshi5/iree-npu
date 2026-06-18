// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Device — the central integration point of the runtime backend
// =============================================================================
//
// WHAT A DEVICE IS IN IREE
// --------------------------
// An `iree_hal_device_t` represents one piece of hardware (or, here, one
// virtual emulated NPU).  It is the object the rest of IREE talks to in order
// to:
//   - Allocate buffers (memory on the device).
//   - Create command buffers, semaphores, events, channels, executables.
//   - Submit work to the device's queue (the queue_* functions).
//
// This file is THE most important file in the runtime backend because its
// `queue_execute` function is where recorded dispatches actually get run
// through the C ISA simulator.
//
// THE BIG PICTURE — WHERE EXECUTION HAPPENS
// --------------------------------------------
//   command_buffer.c  records dispatches (executable + bindings)
//          │
//          ▼
//   device.c queue_execute()   ← YOU ARE HERE
//          │   1. wait on input semaphores
//          │   2. for each recorded dispatch:
//          │        a. resolve entry point from executable.c
//          │        b. map each HAL buffer → host pointer
//          │        c. call npu_execute()  (npu_sim.c)
//          │        d. unmap buffers
//          │   3. signal output semaphores
//          ▼
//   npu_sim.c  interprets the instruction bytes → does the matmul
//
// KEY DESIGN DECISIONS
// ---------------------
// 1. HEAP ALLOCATOR INSTEAD OF A CUSTOM ALLOCATOR.
//    A full HAL allocator needs ~20 vtable methods (allocate/import/export/
//    map/unmap/...).  Instead we call iree_hal_allocator_create_heap() which
//    gives us a complete, correct CPU heap allocator for free.  The buffers it
//    produces are plain host memory — perfect for an emulator that reads/writes
//    via host pointers.  A real NPU would need a custom allocator that wraps
//    device memory (e.g. DMA buffers).
//
// 2. SYNCHRONOUS EXECUTION.
//    queue_execute() runs the work inline on the calling thread and returns
//    only after the matmul is done.  There is no async worker thread.  This is
//    the simplest correct model.  local_task/ shows the multi-threaded variant.
//
// 3. REAL SEMAPHORES (copied from local_sync).
//    Even though execution is synchronous, IREE's queue API is built around
//    semaphores.  We wait on input semaphores before running and signal output
//    semaphores after, so the device composes correctly with the rest of IREE.
//
// 4. queue_fill / queue_copy / queue_update DONE DIRECTLY (not via command
//    buffer).  These are simple memory operations; we perform them inline using
//    iree_hal_buffer_map_* rather than routing them through a command buffer
//    (which only handles dispatch).

#include "iree/hal/drivers/npu/device.h"
#include "iree/hal/drivers/npu/npu_exec.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "iree/async/frontier.h"
#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/npu/api.h"
#include "iree/hal/drivers/npu/channel.h"
#include "iree/hal/drivers/npu/command_buffer.h"
#include "iree/hal/drivers/npu/npu_sim.h"
#include "iree/hal/drivers/npu/event.h"
#include "iree/hal/drivers/npu/executable.h"
#include "iree/hal/drivers/npu/executable_cache.h"
#include "iree/hal/drivers/npu/semaphore.h"
#include "iree/hal/utils/file_registry.h"
#include "iree/hal/utils/file_transfer.h"
#include "iree/hal/utils/queue_emulation.h"
#include "iree/hal/utils/queue_host_call_emulation.h"

// Must match the format string in NPUTarget.cpp and executable_cache.c.
// This is how IREE routes a compiled binary to this runtime backend.
#define IREE_HAL_NPU_EXECUTABLE_FORMAT "npu-npu-fb"

//===----------------------------------------------------------------------===//
// iree_hal_npu_device_t
//===----------------------------------------------------------------------===//

// The device struct holds all per-device state.  Fields:
//   resource          : HAL header (vtable + ref count)
//   identifier        : device name string ("npu"), stored inline at tail
//   host_allocator    : CPU allocator for our own bookkeeping allocations
//   device_allocator  : the heap allocator that creates HAL buffers (the
//                       "device memory" — actually host memory here)
//   proactor_pool     : async I/O engine pool (owns proactors)
//   proactor          : the specific proactor used to create semaphores
//   frontier_tracker  : multi-device synchronization bookkeeping (topology)
//   axis / epoch      : frontier coordinates for ordering across devices
//   channel_provider  : collective communication provider (unused — no NCCL)
//   topology_info     : multi-device topology data (unused for single device)
typedef struct iree_hal_npu_device_t {
  iree_hal_resource_t resource;
  iree_string_view_t identifier;

  iree_allocator_t host_allocator;
  iree_hal_allocator_t* device_allocator;

  iree_async_proactor_pool_t* proactor_pool;
  iree_async_proactor_t* proactor;

  iree_async_frontier_tracker_t* frontier_tracker;
  iree_async_axis_t axis;
  iree_atomic_int64_t epoch;

  iree_hal_channel_provider_t* channel_provider;
  iree_hal_device_topology_info_t topology_info;

  // ELF-based NPU execution engine (replaces the old binding-table simulator).
  iree_hal_npu_exec_device_t* npu_exec_dev;

  // + trailing identifier string storage
} iree_hal_npu_device_t;

static const iree_hal_device_vtable_t iree_hal_npu_device_vtable;

static iree_hal_npu_device_t* iree_hal_npu_device_cast(
    iree_hal_device_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_npu_device_vtable);
  return (iree_hal_npu_device_t*)base_value;
}

//===----------------------------------------------------------------------===//
// Public API: options + create
//===----------------------------------------------------------------------===//

IREE_API_EXPORT void iree_hal_npu_device_options_initialize(
    iree_hal_npu_device_options_t* out_options) {
  memset(out_options, 0, sizeof(*out_options));
}

// Creates the device.  Called by driver.c create_device_by_id/path.
//
// STEPS:
//   1. Allocate struct + trailing identifier bytes.
//   2. Acquire a proactor from the pool (needed to create semaphores).
//   3. Create the heap allocator that will produce HAL buffers.
//
// WHY THE PROACTOR?
// Semaphores are created lazily later (create_semaphore vtable entry), but they
// need a proactor to register their wait callbacks.  We grab proactor index 0
// from the pool now and stash it for that later use.
IREE_API_EXPORT iree_status_t iree_hal_npu_device_create(
    iree_string_view_t identifier,
    const iree_hal_npu_device_options_t* options,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  IREE_ASSERT_ARGUMENT(options);
  IREE_ASSERT_ARGUMENT(create_params);
  IREE_ASSERT_ARGUMENT(create_params->proactor_pool);
  IREE_ASSERT_ARGUMENT(out_device);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_device = NULL;

  // Allocate struct + identifier string in one allocation.
  iree_hal_npu_device_t* device = NULL;
  iree_host_size_t total_size = sizeof(*device) + identifier.size;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, total_size, (void**)&device));
  iree_hal_resource_initialize(&iree_hal_npu_device_vtable,
                               &device->resource);
  iree_string_view_append_to_buffer(identifier, &device->identifier,
                                    (char*)device + total_size - identifier.size);
  device->host_allocator = host_allocator;

  // Retain the proactor pool and grab proactor 0 for semaphore creation.
  device->proactor_pool = create_params->proactor_pool;
  iree_async_proactor_pool_retain(device->proactor_pool);
  iree_atomic_store(&device->epoch, 0, iree_memory_order_relaxed);
  iree_status_t status =
      iree_async_proactor_pool_get(device->proactor_pool, 0, &device->proactor);

  // Create the heap allocator: this is what gives us working HAL buffers
  // without writing a custom allocator.  The "npu" name is used only for
  // diagnostics / statistics.  Both host and device allocations come from the
  // same host_allocator since emulated "device memory" is just host memory.
  if (iree_status_is_ok(status)) {
    status = iree_hal_allocator_create_heap(
        iree_make_cstring_view("npu"), host_allocator, host_allocator,
        &device->device_allocator);
  }

  if (iree_status_is_ok(status)) {
    status = iree_hal_npu_exec_device_create(&device->npu_exec_dev);
  }

  if (iree_status_is_ok(status)) {
    *out_device = (iree_hal_device_t*)device;
  } else {
    // On failure, release frees everything we allocated above.
    iree_hal_device_release((iree_hal_device_t*)device);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Topology + lifecycle helpers
//===----------------------------------------------------------------------===//

// Topology info describes how this device relates to other devices in a
// multi-device system (for peer-to-peer transfers and cross-device ordering).
// For a single emulated device there are no peers, but we still register an
// "axis" with the frontier tracker so multi-device IREE code paths work.
static void iree_hal_npu_device_clear_topology_info(
    iree_hal_npu_device_t* device) {
  if (device->frontier_tracker) {
    // Retire our axis so other devices stop waiting on us.
    iree_async_frontier_tracker_retire_axis(
        device->frontier_tracker, device->axis,
        iree_status_from_code(IREE_STATUS_CANCELLED));
    iree_async_frontier_tracker_release(device->frontier_tracker);
    device->frontier_tracker = NULL;
    device->axis = 0;
  }
  memset(&device->topology_info, 0, sizeof(device->topology_info));
}

static void iree_hal_npu_device_destroy(iree_hal_device_t* base_device) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  iree_allocator_t host_allocator = iree_hal_device_host_allocator(base_device);
  IREE_TRACE_ZONE_BEGIN(z0);

  // Release in reverse order of acquisition.
  iree_hal_npu_exec_device_destroy(device->npu_exec_dev);
  iree_hal_npu_device_clear_topology_info(device);
  iree_hal_allocator_release(device->device_allocator);
  iree_hal_channel_provider_release(device->channel_provider);
  iree_async_proactor_pool_release(device->proactor_pool);
  iree_allocator_free(host_allocator, device);

  IREE_TRACE_ZONE_END(z0);
}

static iree_string_view_t iree_hal_npu_device_id(
    iree_hal_device_t* base_device) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  return device->identifier;
}

static iree_allocator_t iree_hal_npu_device_host_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  return device->host_allocator;
}

static iree_hal_allocator_t* iree_hal_npu_device_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  return device->device_allocator;
}

// Allows IREE to swap in a different allocator (e.g. a pooling/caching wrapper
// around ours).  Standard retain-new/release-old swap.
static void iree_hal_npu_replace_device_allocator(
    iree_hal_device_t* base_device, iree_hal_allocator_t* new_allocator) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  iree_hal_allocator_retain(new_allocator);
  iree_hal_allocator_release(device->device_allocator);
  device->device_allocator = new_allocator;
}

static void iree_hal_npu_replace_channel_provider(
    iree_hal_device_t* base_device,
    iree_hal_channel_provider_t* new_provider) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  iree_hal_channel_provider_retain(new_provider);
  iree_hal_channel_provider_release(device->channel_provider);
  device->channel_provider = new_provider;
}

// trim() asks the device to free cached/unused memory back to the OS.
// We forward to the heap allocator which can release its free pools.
static iree_status_t iree_hal_npu_device_trim(
    iree_hal_device_t* base_device) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  return iree_hal_allocator_trim(device->device_allocator);
}

//===----------------------------------------------------------------------===//
// Queries — how IREE asks the device about its capabilities
//===----------------------------------------------------------------------===//

// query_i64 answers integer-valued capability questions keyed by
// (category, key).  IREE uses these to make scheduling/compatibility decisions.
//
// CRITICAL: the "hal.executable.format" query is how IREE confirms this device
// can run a given compiled binary.  We must return 1 for our exact format
// string, matching what the compiler embedded.  If this mismatches, IREE will
// refuse to load the executable.
static iree_status_t iree_hal_npu_device_query_i64(
    iree_hal_device_t* base_device, iree_string_view_t category,
    iree_string_view_t key, int64_t* out_value) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  *out_value = 0;

  // "hal.device.id" — does this device's identifier match the requested glob?
  if (iree_string_view_equal(category, IREE_SV("hal.device.id"))) {
    *out_value =
        iree_string_view_match_pattern(device->identifier, key) ? 1 : 0;
    return iree_ok_status();
  }

  // "hal.executable.format" — can we run a binary of this format?
  if (iree_string_view_equal(category, IREE_SV("hal.executable.format"))) {
    *out_value = iree_string_view_equal(
                     key,
                     iree_make_cstring_view(IREE_HAL_NPU_EXECUTABLE_FORMAT))
                     ? 1
                     : 0;
    return iree_ok_status();
  }

  // Concurrency hints — we run one thing at a time (synchronous, single queue).
  if (iree_string_view_equal(category, IREE_SV("hal.device"))) {
    if (iree_string_view_equal(key, IREE_SV("concurrency"))) {
      *out_value = 1;
      return iree_ok_status();
    }
  } else if (iree_string_view_equal(category, IREE_SV("hal.dispatch"))) {
    if (iree_string_view_equal(key, IREE_SV("concurrency"))) {
      *out_value = 1;
      return iree_ok_status();
    }
  }

  return iree_make_status(
      IREE_STATUS_NOT_FOUND,
      "unknown device configuration key value '%.*s :: %.*s'",
      (int)category.size, category.data, (int)key.size, key.data);
}

// query_capabilities reports feature flags (e.g. unified memory, peer access).
// We have none of those special capabilities, so return all-zero.
static iree_status_t iree_hal_npu_device_query_capabilities(
    iree_hal_device_t* base_device,
    iree_hal_device_capabilities_t* out_capabilities) {
  memset(out_capabilities, 0, sizeof(*out_capabilities));
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Topology vtable entries
//===----------------------------------------------------------------------===//

static const iree_hal_device_topology_info_t*
iree_hal_npu_device_topology_info(iree_hal_device_t* base_device) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  return &device->topology_info;
}

// Describes the connection between two devices (bandwidth, p2p capability).
// Single-device backend: nothing to refine.
static iree_status_t iree_hal_npu_device_refine_topology_edge(
    iree_hal_device_t* src_device, iree_hal_device_t* dst_device,
    iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

// Called by IREE to wire this device into a multi-device topology.
// We register our axis with the shared frontier tracker so cross-device
// ordering works, then store the topology info.
static iree_status_t iree_hal_npu_device_assign_topology_info(
    iree_hal_device_t* base_device,
    const iree_hal_device_topology_info_t* topology_info) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  if (!topology_info) {
    iree_hal_npu_device_clear_topology_info(device);
    return iree_ok_status();
  }
  iree_async_frontier_tracker_t* frontier_tracker =
      topology_info->frontier.tracker;
  iree_async_axis_t axis = topology_info->frontier.base_axis;
  IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_register_axis(
      frontier_tracker, axis, /*semaphore=*/NULL));
  device->topology_info = *topology_info;
  device->frontier_tracker = frontier_tracker;
  device->axis = axis;
  iree_async_frontier_tracker_retain(device->frontier_tracker);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Object factories — each forwards to the matching <object>.c create function
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_npu_device_create_channel(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_hal_npu_channel_create(
      params, iree_hal_device_host_allocator(base_device), out_channel);
}

static iree_status_t iree_hal_npu_device_create_command_buffer(
    iree_hal_device_t* base_device, iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity, iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  return iree_hal_npu_command_buffer_create(
      iree_hal_device_allocator(base_device), mode, command_categories,
      queue_affinity, binding_capacity,
      iree_hal_device_host_allocator(base_device), out_command_buffer);
}

static iree_status_t iree_hal_npu_device_create_event(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_event_flags_t flags, iree_hal_event_t** out_event) {
  return iree_hal_npu_event_create(queue_affinity, flags,
                                       iree_hal_device_host_allocator(base_device),
                                       out_event);
}

static iree_status_t iree_hal_npu_device_create_executable_cache(
    iree_hal_device_t* base_device, iree_string_view_t identifier,
    iree_hal_executable_cache_t** out_executable_cache) {
  return iree_hal_npu_executable_cache_create(
      identifier, iree_hal_device_host_allocator(base_device),
      out_executable_cache);
}

// Importing an external file (e.g. mmap'd weights).  We use the generic helper
// since our buffers are plain host memory.
static iree_status_t iree_hal_npu_device_import_file(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_memory_access_t access, iree_io_file_handle_t* handle,
    iree_hal_external_file_flags_t flags, iree_hal_file_t** out_file) {
  return iree_hal_file_from_handle(
      /*device_allocator=*/NULL, queue_affinity, access, handle,
      /*proactor=*/NULL, iree_hal_device_host_allocator(base_device), out_file);
}

// Semaphore creation needs the proactor we stashed at device_create time.
static iree_status_t iree_hal_npu_device_create_semaphore(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  return iree_hal_npu_semaphore_create(device->proactor, queue_affinity,
                                           initial_value, flags,
                                           device->host_allocator,
                                           out_semaphore);
}

// Our semaphores are CPU-only (host visible), not native NPU fences.
static iree_hal_semaphore_compatibility_t
iree_hal_npu_device_query_semaphore_compatibility(
    iree_hal_device_t* base_device, iree_hal_semaphore_t* semaphore) {
  return IREE_HAL_SEMAPHORE_COMPATIBILITY_HOST_ONLY;
}

static iree_status_t iree_hal_npu_device_query_queue_pool_backend(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_queue_pool_backend_t* out_backend) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: queue pool backend not implemented");
}

//===----------------------------------------------------------------------===//
// Queue operations — the synchronous wait → do work → signal pattern
//===----------------------------------------------------------------------===//
//
// Every queue_* operation in IREE follows the same contract:
//   1. Wait until all `wait_semaphore_list` semaphores reach their values.
//   2. Do the actual work.
//   3. On success: signal all `signal_semaphore_list` semaphores.
//      On failure: FAIL those semaphores (propagating the error downstream).
//
// We factor steps 1 and 3 into the two helpers below so every queue_* function
// reads as: begin() → work → end().  Because NPU is synchronous, "wait" is a
// real blocking wait and the work runs inline before we signal.

// Step 1: block until all input dependencies are satisfied.
static inline iree_status_t iree_hal_npu_queue_op_begin(
    const iree_hal_semaphore_list_t wait_semaphore_list) {
  return iree_hal_semaphore_list_wait(wait_semaphore_list,
                                      iree_infinite_timeout(),
                                      IREE_ASYNC_WAIT_FLAG_NONE);
}

// Step 3: signal on success; on failure, propagate the error into the
// semaphores so downstream waiters observe the failure instead of hanging.
static inline iree_status_t iree_hal_npu_queue_op_end(
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return iree_hal_semaphore_list_signal(signal_semaphore_list,
                                          /*frontier=*/NULL);
  }
  // Clone because fail() takes ownership but we also return `status`.
  iree_hal_semaphore_list_fail(signal_semaphore_list,
                               iree_status_clone(status));
  return status;
}

// queue_alloca: wait, allocate a buffer from the heap allocator, signal.
static iree_status_t iree_hal_npu_device_queue_alloca(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_pool_t* pool, iree_hal_buffer_params_t params,
    iree_device_size_t allocation_size, iree_hal_alloca_flags_t flags,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);
  IREE_RETURN_IF_ERROR(iree_hal_npu_queue_op_begin(wait_semaphore_list));
  iree_hal_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_allocator_allocate_buffer(
      device->device_allocator, params, allocation_size, &buffer);
  status = iree_hal_npu_queue_op_end(signal_semaphore_list, status);
  if (iree_status_is_ok(status)) {
    *out_buffer = buffer;
  } else {
    iree_hal_buffer_release(buffer);
  }
  return status;
}

// queue_dealloca: wait, release the buffer, signal.
static iree_status_t iree_hal_npu_device_queue_dealloca(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* buffer, iree_hal_dealloca_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_npu_queue_op_begin(wait_semaphore_list));
  iree_hal_buffer_release(buffer);
  return iree_hal_npu_queue_op_end(signal_semaphore_list, iree_ok_status());
}

// queue_fill: wait, fill a buffer region with a repeating pattern, signal.
// Done directly via map_fill rather than through a command buffer.
static iree_status_t iree_hal_npu_device_queue_fill(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, const void* pattern,
    iree_host_size_t pattern_length, iree_hal_fill_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_npu_queue_op_begin(wait_semaphore_list));
  iree_status_t status = iree_hal_buffer_map_fill(
      target_buffer, target_offset, length, pattern, pattern_length);
  return iree_hal_npu_queue_op_end(signal_semaphore_list, status);
}

// queue_update: wait, copy host memory → device buffer, signal.
static iree_status_t iree_hal_npu_device_queue_update(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    const void* source_buffer, iree_host_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, iree_hal_update_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_npu_queue_op_begin(wait_semaphore_list));
  iree_status_t status = iree_hal_buffer_map_write(
      target_buffer, target_offset,
      (const uint8_t*)source_buffer + source_offset, length);
  return iree_hal_npu_queue_op_end(signal_semaphore_list, status);
}

// queue_copy: wait, copy device buffer → device buffer, signal.
// We map the source for reading, write its contents into the target, unmap.
static iree_status_t iree_hal_npu_device_queue_copy(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, iree_hal_copy_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_npu_queue_op_begin(wait_semaphore_list));
  iree_hal_buffer_mapping_t source_mapping = {{0}};
  iree_status_t status =
      iree_hal_buffer_map_range(source_buffer, IREE_HAL_MAPPING_MODE_SCOPED,
                                IREE_HAL_MEMORY_ACCESS_READ, source_offset,
                                length, &source_mapping);
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_map_write(target_buffer, target_offset,
                                       source_mapping.contents.data,
                                       source_mapping.contents.data_length);
    // join() keeps the first error if either the write or the unmap fails.
    status =
        iree_status_join(status, iree_hal_buffer_unmap_range(&source_mapping));
  }
  return iree_hal_npu_queue_op_end(signal_semaphore_list, status);
}

// queue_read / queue_write move data between files and buffers.
// We delegate to IREE's generic streaming helpers which chunk the transfer.
static iree_status_t iree_hal_npu_device_queue_read(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_file_t* source_file, uint64_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, iree_hal_read_flags_t flags) {
  iree_hal_file_transfer_options_t options = {
      .chunk_count = IREE_HAL_FILE_TRANSFER_CHUNK_COUNT_DEFAULT,
      .chunk_size = IREE_HAL_FILE_TRANSFER_CHUNK_SIZE_DEFAULT,
  };
  return iree_hal_device_queue_read_streaming(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      source_file, source_offset, target_buffer, target_offset, length, flags,
      options);
}

static iree_status_t iree_hal_npu_device_queue_write(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_file_t* target_file, uint64_t target_offset,
    iree_device_size_t length, iree_hal_write_flags_t flags) {
  iree_hal_file_transfer_options_t options = {
      .chunk_count = IREE_HAL_FILE_TRANSFER_CHUNK_COUNT_DEFAULT,
      .chunk_size = IREE_HAL_FILE_TRANSFER_CHUNK_SIZE_DEFAULT,
  };
  return iree_hal_device_queue_write_streaming(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      source_buffer, source_offset, target_file, target_offset, length, flags,
      options);
}

// Host calls let the program call back into the host environment.
// We use IREE's emulated helper which runs the call synchronously.
static iree_status_t iree_hal_npu_device_queue_host_call(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_host_call_t call, const uint64_t args[4],
    iree_hal_host_call_flags_t flags) {
  return iree_hal_device_queue_emulated_host_call(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      call, args, flags);
}

// queue_dispatch is the "single dispatch without an explicit command buffer"
// path.  IREE's emulation helper wraps the dispatch in a one-shot command
// buffer and routes it through queue_execute below — so all execution
// ultimately funnels through queue_execute.
static iree_status_t iree_hal_npu_device_queue_dispatch(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_executable_t* executable,
    iree_hal_executable_function_t export_ordinal,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    const iree_hal_buffer_ref_list_t bindings,
    iree_hal_dispatch_flags_t flags) {
  return iree_hal_device_queue_emulated_dispatch(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      executable, export_ordinal, config, constants, bindings, flags);
}

//===----------------------------------------------------------------------===//
// queue_execute — THE HEART OF THE BACKEND
//===----------------------------------------------------------------------===//
//
// This plays back a recorded command buffer.  It is where the matmul actually
// runs.  The sequence:
//   1. Wait on input semaphores.
//   2. If the command buffer is ours, iterate its recorded dispatches:
//        a. Resolve the entry point (gives us the npu_code bytes).
//        b. Map every binding buffer to a host pointer.
//        c. Call npu_execute() — the C ISA simulator runs the matmul.
//        d. Unmap all bindings.
//   3. Signal output semaphores (or fail them on error).
//
// BINDING ACCESS CONVENTION:
// The last binding is the OUTPUT (mapped WRITE); all earlier bindings are
// INPUTS (mapped READ).  This matches the matmul convention lhs, rhs → out
// where lhs/rhs are inputs and out is the last binding.  npu_execute()
// reads the binding indices from the instruction itself, so the mapping access
// here only needs to be permissive enough for the simulator's reads/writes.
static iree_status_t iree_hal_npu_device_queue_execute(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_execute_flags_t flags) {
  iree_hal_npu_device_t* device = iree_hal_npu_device_cast(base_device);

  // Step 1: wait for all input semaphore dependencies.
  IREE_RETURN_IF_ERROR(iree_hal_npu_queue_op_begin(wait_semaphore_list));

  iree_status_t status = iree_ok_status();

  // Step 2: replay recorded dispatches (only if it's our command buffer type).
  if (command_buffer &&
      iree_hal_npu_command_buffer_isa(command_buffer)) {
    iree_host_size_t command_count = 0;
    const iree_hal_npu_cmd_t* commands =
        iree_hal_npu_command_buffer_commands(command_buffer,
                                                 &command_count);

    for (iree_host_size_t i = 0;
         i < command_count && iree_status_is_ok(status); ++i) {
      switch (commands[i].type) {
        case IREE_HAL_NPU_CMD_DISPATCH: {
          const iree_hal_npu_dispatch_cmd_t* cmd = &commands[i].dispatch;

          // Step 2a: resolve the entry point — gives us the npu_code instruction
          // bytes.  Reconstruct the opaque function struct from the stored uint32.
          const iree_hal_npu_entry_point_t* ep =
              iree_hal_npu_executable_entry_point(
                  cmd->executable,
                  iree_hal_executable_function_from_index(cmd->export_ordinal));
          if (!ep) {
            status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                      "npu: entry point ordinal %" PRIu32
                                      " out of range",
                                      cmd->export_ordinal);
            break;
          }

          // Step 2b: load ELF kernel and get function handle.
          iree_hal_npu_exec_module_t* exec_mod = NULL;
          iree_hal_npu_exec_fn_t*     exec_fn  = NULL;
          if (iree_status_is_ok(status)) {
            status = iree_hal_npu_exec_module_load(
                device->npu_exec_dev, &exec_mod,
                ep->npu_code, ep->npu_code_length);
          }
          if (iree_status_is_ok(status)) {
            // ep->name.data is null-terminated (FlatBuffer string guarantee).
            status = iree_hal_npu_exec_get_function(
                exec_mod, &exec_fn, ep->name.data);
          }

          // Step 2c: map host buffers and copy inputs into NPU address space.
          iree_hal_buffer_mapping_t
              mappings[IREE_HAL_NPU_MAX_BINDINGS_PER_DISPATCH];
          iree_hal_npu_devptr_t
              npu_ptrs[IREE_HAL_NPU_MAX_BINDINGS_PER_DISPATCH];
          iree_host_size_t mapped_count = 0;
          memset(npu_ptrs, 0, sizeof(npu_ptrs));

          for (iree_host_size_t b = 0;
               b < cmd->binding_count && iree_status_is_ok(status); ++b) {
            iree_hal_buffer_ref_t resolved;
            status = iree_hal_buffer_binding_table_resolve_ref(
                binding_table, cmd->bindings[b], &resolved);
            if (!iree_status_is_ok(status)) break;

            status = iree_hal_buffer_map_range(
                resolved.buffer, IREE_HAL_MAPPING_MODE_SCOPED,
                IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
                resolved.offset, resolved.length, &mappings[b]);
            if (!iree_status_is_ok(status)) break;
            ++mapped_count;

            uint32_t byte_len = (uint32_t)mappings[b].contents.data_length;
            status = iree_hal_npu_exec_malloc(device->npu_exec_dev,
                                              &npu_ptrs[b], byte_len);
            if (!iree_status_is_ok(status)) break;

            // Copy inputs; the output binding is written by the kernel.
            bool is_output = (b == cmd->binding_count - 1);
            if (!is_output) {
              status = iree_hal_npu_exec_htod(device->npu_exec_dev, npu_ptrs[b],
                                              mappings[b].contents.data,
                                              byte_len);
            }
          }

          // Step 2d: launch kernel with NPU device addresses in r0–r3.
          if (iree_status_is_ok(status) && exec_fn) {
            iree_hal_npu_devptr_t r0 =
                cmd->binding_count > 0 ? npu_ptrs[0] : 0;
            iree_hal_npu_devptr_t r1 =
                cmd->binding_count > 1 ? npu_ptrs[1] : 0;
            iree_hal_npu_devptr_t r2 =
                cmd->binding_count > 2 ? npu_ptrs[2] : 0;
            iree_hal_npu_devptr_t r3 =
                cmd->binding_count > 3 ? npu_ptrs[3] : 0;
            status = iree_hal_npu_exec_launch(exec_fn, r0, r1, r2, r3);
          }

          // Step 2e: copy output binding back to host.
          if (iree_status_is_ok(status) && mapped_count > 0) {
            iree_host_size_t out_b = cmd->binding_count - 1;
            if (npu_ptrs[out_b]) {
              uint32_t byte_len =
                  (uint32_t)mappings[out_b].contents.data_length;
              status = iree_hal_npu_exec_dtoh(device->npu_exec_dev,
                                              mappings[out_b].contents.data,
                                              npu_ptrs[out_b], byte_len);
            }
          }

          // Step 2f: free NPU allocations.
          for (iree_host_size_t b = 0; b < cmd->binding_count; ++b) {
            iree_hal_npu_exec_free(device->npu_exec_dev, npu_ptrs[b]);
          }
          if (exec_mod) iree_hal_npu_exec_module_unload(exec_mod);

          // Step 2g: unmap host buffers regardless of execution status.
          for (iree_host_size_t b = 0; b < mapped_count; ++b) {
            iree_status_t unmap = iree_hal_buffer_unmap_range(&mappings[b]);
            status = iree_status_join(status, unmap);
          }
          break;
        }

        case IREE_HAL_NPU_CMD_COPY: {
          const iree_hal_npu_copy_cmd_t* cmd = &commands[i].copy;

          iree_hal_buffer_ref_t src, dst;
          status = iree_hal_buffer_binding_table_resolve_ref(
              binding_table, cmd->source, &src);
          if (!iree_status_is_ok(status)) break;
          status = iree_hal_buffer_binding_table_resolve_ref(
              binding_table, cmd->target, &dst);
          if (!iree_status_is_ok(status)) break;

          iree_hal_buffer_mapping_t src_map, dst_map;
          status = iree_hal_buffer_map_range(src.buffer,
                                             IREE_HAL_MAPPING_MODE_SCOPED,
                                             IREE_HAL_MEMORY_ACCESS_READ,
                                             src.offset, src.length, &src_map);
          if (!iree_status_is_ok(status)) break;
          status = iree_hal_buffer_map_range(dst.buffer,
                                             IREE_HAL_MAPPING_MODE_SCOPED,
                                             IREE_HAL_MEMORY_ACCESS_WRITE,
                                             dst.offset, dst.length, &dst_map);
          if (!iree_status_is_ok(status)) {
            iree_hal_buffer_unmap_range(&src_map);
            break;
          }

          memcpy(dst_map.contents.data, src_map.contents.data,
                 src_map.contents.data_length);

          status = iree_status_join(status,
                                    iree_hal_buffer_unmap_range(&dst_map));
          status = iree_status_join(status,
                                    iree_hal_buffer_unmap_range(&src_map));
          break;
        }

        default:
          break;
      }
    }
  }

  // Step 3: signal (or fail) output semaphores.
  return iree_hal_npu_queue_op_end(signal_semaphore_list, status);
}

// queue_flush would force-submit any deferred work.  Our queue_execute runs
// synchronously, so there's never anything pending — nothing to flush.
static iree_status_t iree_hal_npu_device_queue_flush(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity) {
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Profiling / capture (all UNIMPLEMENTED — no Tracy/RenderDoc support yet)
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_npu_device_profiling_begin(
    iree_hal_device_t* base_device,
    const iree_hal_device_profiling_options_t* options) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: profiling not implemented");
}

static iree_status_t iree_hal_npu_device_profiling_flush(
    iree_hal_device_t* base_device) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: profiling not implemented");
}

static iree_status_t iree_hal_npu_device_profiling_end(
    iree_hal_device_t* base_device) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: profiling not implemented");
}

static iree_status_t iree_hal_npu_device_external_capture_begin(
    iree_hal_device_t* base_device,
    const iree_hal_device_external_capture_options_t* options) {
  (void)base_device;
  (void)options;
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: external capture not implemented");
}

static iree_status_t iree_hal_npu_device_external_capture_end(
    iree_hal_device_t* base_device) {
  (void)base_device;
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: external capture not implemented");
}

//===----------------------------------------------------------------------===//
// vtable — maps every HAL device operation to our implementation above
//===----------------------------------------------------------------------===//

static const iree_hal_device_vtable_t iree_hal_npu_device_vtable = {
    .destroy = iree_hal_npu_device_destroy,
    .id = iree_hal_npu_device_id,
    .host_allocator = iree_hal_npu_device_host_allocator,
    .device_allocator = iree_hal_npu_device_allocator,
    .replace_device_allocator = iree_hal_npu_replace_device_allocator,
    .replace_channel_provider = iree_hal_npu_replace_channel_provider,
    .trim = iree_hal_npu_device_trim,
    .query_i64 = iree_hal_npu_device_query_i64,
    .query_capabilities = iree_hal_npu_device_query_capabilities,
    .topology_info = iree_hal_npu_device_topology_info,
    .refine_topology_edge = iree_hal_npu_device_refine_topology_edge,
    .assign_topology_info = iree_hal_npu_device_assign_topology_info,
    .create_channel = iree_hal_npu_device_create_channel,
    .create_command_buffer = iree_hal_npu_device_create_command_buffer,
    .create_event = iree_hal_npu_device_create_event,
    .create_executable_cache = iree_hal_npu_device_create_executable_cache,
    .import_file = iree_hal_npu_device_import_file,
    .create_semaphore = iree_hal_npu_device_create_semaphore,
    .query_semaphore_compatibility =
        iree_hal_npu_device_query_semaphore_compatibility,
    .query_queue_pool_backend =
        iree_hal_npu_device_query_queue_pool_backend,
    .queue_alloca = iree_hal_npu_device_queue_alloca,
    .queue_dealloca = iree_hal_npu_device_queue_dealloca,
    .queue_fill = iree_hal_npu_device_queue_fill,
    .queue_update = iree_hal_npu_device_queue_update,
    .queue_copy = iree_hal_npu_device_queue_copy,
    .queue_read = iree_hal_npu_device_queue_read,
    .queue_write = iree_hal_npu_device_queue_write,
    .queue_host_call = iree_hal_npu_device_queue_host_call,
    .queue_dispatch = iree_hal_npu_device_queue_dispatch,
    .queue_execute = iree_hal_npu_device_queue_execute,
    .queue_flush = iree_hal_npu_device_queue_flush,
    .profiling_begin = iree_hal_npu_device_profiling_begin,
    .profiling_flush = iree_hal_npu_device_profiling_flush,
    .profiling_end = iree_hal_npu_device_profiling_end,
    .external_capture_begin = iree_hal_npu_device_external_capture_begin,
    .external_capture_end = iree_hal_npu_device_external_capture_end,
};
