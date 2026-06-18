// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Semaphore — async timeline semaphore for queue synchronization
// =============================================================================
//
// WHAT A SEMAPHORE IS IN IREE
// ----------------------------
// IREE uses "timeline semaphores" for all queue synchronization.  Unlike
// binary semaphores, a timeline semaphore has a monotonically increasing
// integer value.  Work waits until the semaphore reaches a target value, then
// signals it to a new (higher) value when done.
//
// Example (inference loop):
//   sem.value = 0
//   queue_alloca(wait=[], signal=[(sem, 1)])  → allocates buffers
//   queue_execute(wait=[(sem, 1)], signal=[(sem, 2)])  → runs matmul
//   sem.wait(2)  → host waits for result
//
// WHY COPY FROM local_sync?
// --------------------------
// The `local_sync` driver has a complete, working async timeline semaphore
// implementation (`sync_semaphore.c`) based on `iree_async_semaphore_t`.
// Re-implementing it from scratch would be error-prone.  We copy that pattern
// directly.
//
// WHAT iree_async_semaphore_t PROVIDES
// --------------------------------------
// It is a proactor-backed semaphore that:
//   - Stores the current timeline value atomically.
//   - Maintains a list of pending waits (timepoints).
//   - When signal() is called, advances the value and dispatches all waiters
//     whose target value has been reached.
//
// WHAT A PROACTOR IS
// -------------------
// `iree_async_proactor_t` is the async I/O engine.  The semaphore uses it to
// schedule "when this semaphore reaches value N, call these callbacks".
// We get the proactor from the proactor pool in device_create():
//   iree_async_proactor_pool_get(device->proactor_pool, 0, &device->proactor)
//
// HOW signal() WORKS (in our code)
// ----------------------------------
//   1. iree_async_semaphore_advance_timeline() — atomically updates the value
//      and marks all timepoints <= new_value as ready.
//   2. iree_async_semaphore_dispatch_timepoints() — wakes up any threads
//      blocked in wait() that are now satisfied.
//
// HOW wait() WORKS (in our code)
// --------------------------------
// iree_async_semaphore_multi_wait() blocks the calling thread until the
// semaphore reaches the target value.  Uses futex/condvar internally — does
// not spin.

#include "iree/hal/drivers/npu/semaphore.h"

#include "iree/async/semaphore.h"

//===----------------------------------------------------------------------===//
// Internal struct
//===----------------------------------------------------------------------===//

// The semaphore struct embeds `iree_async_semaphore_t` as its first member.
// This allows IREE to cast between iree_hal_semaphore_t, iree_async_semaphore_t,
// and iree_hal_npu_semaphore_t using pointer arithmetic.
//
// iree_async_semaphore_t uses `frontier_offset` to locate additional data
// appended after it (the "frontier" — set of pending waiters).  The layout()
// call computes how many bytes to allocate for all of it.
typedef struct iree_hal_npu_semaphore_t {
  iree_async_semaphore_t async;  // MUST be first — vtable cast relies on it
  iree_allocator_t host_allocator;
} iree_hal_npu_semaphore_t;

static const iree_hal_semaphore_vtable_t iree_hal_npu_semaphore_vtable;

static iree_hal_npu_semaphore_t* iree_hal_npu_semaphore_cast(
    iree_hal_semaphore_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_npu_semaphore_vtable);
  return (iree_hal_npu_semaphore_t*)base_value;
}

//===----------------------------------------------------------------------===//
// Create
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_npu_semaphore_create(
    iree_async_proactor_t* proactor, iree_hal_queue_affinity_t queue_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_allocator_t host_allocator, iree_hal_semaphore_t** out_semaphore) {
  IREE_ASSERT_ARGUMENT(proactor);
  IREE_ASSERT_ARGUMENT(out_semaphore);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_semaphore = NULL;

  iree_hal_npu_semaphore_t* semaphore = NULL;

  // Compute total allocation size: sizeof(semaphore) + frontier state.
  // The frontier state is variable-size data appended after the struct.
  // `iree_async_semaphore_layout()` returns:
  //   frontier_offset — byte offset from start of allocation to frontier data
  //   total_size      — total bytes to allocate
  iree_host_size_t frontier_offset = 0, total_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_async_semaphore_layout(sizeof(*semaphore), /*frontier_count=*/0,
                                      &frontier_offset, &total_size));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, total_size,
                                (void**)&semaphore));

  // Initialize the embedded async semaphore.
  // The vtable cast (to iree_async_semaphore_vtable_t*) works because
  // iree_hal_semaphore_vtable_t has iree_async_semaphore_vtable_t as its
  // first member — so pointers are ABI-compatible.
  iree_async_semaphore_initialize(
      (const iree_async_semaphore_vtable_t*)&iree_hal_npu_semaphore_vtable,
      proactor, initial_value, frontier_offset, /*flags=*/0, &semaphore->async);
  semaphore->host_allocator = host_allocator;

  // Cast: iree_hal_semaphore_cast(async*) → iree_hal_semaphore_t*
  // This works because iree_async_semaphore_t's resource field IS an
  // iree_hal_semaphore_t resource (by layout convention).
  *out_semaphore = iree_hal_semaphore_cast(&semaphore->async);
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Lifecycle and query
//===----------------------------------------------------------------------===//

static void iree_hal_npu_semaphore_destroy(
    iree_async_semaphore_t* base_semaphore) {
  iree_hal_npu_semaphore_t* semaphore =
      iree_hal_npu_semaphore_cast(iree_hal_semaphore_cast(base_semaphore));
  iree_allocator_t host_allocator = semaphore->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_async_semaphore_deinitialize(&semaphore->async);
  iree_allocator_free(host_allocator, semaphore);
  IREE_TRACE_ZONE_END(z0);
}

// Returns the current timeline value, or the failure sentinel if the semaphore
// has been put into a failed state (e.g. by iree_hal_semaphore_list_fail()).
static uint64_t iree_hal_npu_semaphore_query(
    iree_async_semaphore_t* base_semaphore) {
  // Check if the semaphore has been failed (error propagation path).
  iree_status_t failure = (iree_status_t)iree_atomic_load(
      &base_semaphore->failure_status, iree_memory_order_acquire);
  if (!iree_status_is_ok(failure)) {
    return iree_hal_status_as_semaphore_failure(failure);
  }
  // Return the current timeline value.
  return (uint64_t)iree_atomic_load(&base_semaphore->timeline_value,
                                    iree_memory_order_acquire);
}

//===----------------------------------------------------------------------===//
// Signal
//===----------------------------------------------------------------------===//

// Advances the timeline to `new_value` and wakes up any waiting threads.
// Called by device.c queue_op_end() after successfully completing a queue op.
//
// Step 1: advance_timeline() atomically stores new_value and marks timepoints
//         with target <= new_value as "ready to fire".
// Step 2: dispatch_timepoints() wakes blocked threads and/or fires callbacks
//         for all now-ready timepoints.
static iree_status_t iree_hal_npu_semaphore_signal(
    iree_async_semaphore_t* base_semaphore, uint64_t new_value,
    const iree_async_frontier_t* frontier) {
  iree_status_t status =
      iree_async_semaphore_advance_timeline(base_semaphore, new_value,
                                            frontier);
  if (!iree_status_is_ok(status)) return status;
  iree_async_semaphore_dispatch_timepoints(base_semaphore, new_value);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Wait
//===----------------------------------------------------------------------===//

// Blocks the calling thread until the semaphore reaches `value` or `timeout`
// expires.  Uses iree_async_semaphore_multi_wait() which is backed by a futex
// on Linux (condvar on other platforms) — no spinning.
static iree_status_t iree_hal_npu_semaphore_wait(
    iree_hal_semaphore_t* base_semaphore, uint64_t value,
    iree_timeout_t timeout, iree_async_wait_flags_t flags) {
  return iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL,
      (iree_async_semaphore_t**)&base_semaphore,  // pointer to our semaphore
      &value, /*count=*/1, timeout, flags, iree_allocator_system());
}

//===----------------------------------------------------------------------===//
// External timepoints (not implemented — no native NPU fences yet)
//===----------------------------------------------------------------------===//

// These would allow importing/exporting native GPU fence handles (e.g. CUDA
// events, Vulkan semaphores) so that cross-device synchronization can be done
// without round-tripping through the CPU.  NPU is CPU-only.
static iree_status_t iree_hal_npu_semaphore_import_timepoint(
    iree_hal_semaphore_t* base_semaphore, uint64_t value,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_external_timepoint_t external_timepoint) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: timepoint import not implemented");
}

static iree_status_t iree_hal_npu_semaphore_export_timepoint(
    iree_hal_semaphore_t* base_semaphore, uint64_t value,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_external_timepoint_type_t requested_type,
    iree_hal_external_timepoint_flags_t requested_flags,
    iree_hal_external_timepoint_t* IREE_RESTRICT out_external_timepoint) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: timepoint export not implemented");
}

//===----------------------------------------------------------------------===//
// vtable — nested structure
//===----------------------------------------------------------------------===//
//
// The semaphore vtable has a two-level structure:
//   outer: iree_hal_semaphore_vtable_t  — HAL-level operations
//   inner: iree_async_semaphore_vtable_t — async operations (embedded as .async)
//
// The inner vtable (destroy/query/signal) is used by the async runtime.
// The outer vtable (wait/import/export) is used by the HAL layer.
static const iree_hal_semaphore_vtable_t iree_hal_npu_semaphore_vtable = {
    .async = {
        .destroy = iree_hal_npu_semaphore_destroy,
        .query   = iree_hal_npu_semaphore_query,
        .signal  = iree_hal_npu_semaphore_signal,
    },
    .wait             = iree_hal_npu_semaphore_wait,
    .import_timepoint = iree_hal_npu_semaphore_import_timepoint,
    .export_timepoint = iree_hal_npu_semaphore_export_timepoint,
};
