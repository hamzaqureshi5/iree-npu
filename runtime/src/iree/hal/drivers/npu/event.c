// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Event — minimal no-op event object
// =============================================================================
//
// WHAT AN EVENT IS IN IREE
// --------------------------
// Events are lightweight intra-queue synchronization primitives (finer-grained
// than semaphores).  A command buffer can signal an event at one point and wait
// on it at another, letting the device overlap independent work between the two.
//
// WHY THIS IS A NO-OP STUB
// --------------------------
// NPU executes everything synchronously on one thread, so there is no
// overlapping work to coordinate — an event signal is always already satisfied
// by the time anything waits on it.  We therefore only need the object to exist
// (so create_event succeeds and the handle can be passed around); it carries no
// state and does nothing.  The command_buffer.c signal_event/wait_events entries
// return UNIMPLEMENTED, so these objects are never actually waited on.
//
// HOW TO MAKE IT REAL
// --------------------
// For an async/multi-threaded backend, back this with an iree_event_t or an
// atomic flag and implement command_buffer signal/wait against it.

#include "iree/hal/drivers/npu/event.h"

typedef struct iree_hal_npu_event_t {
  iree_hal_resource_t resource;       // HAL header (vtable + ref count)
  iree_allocator_t host_allocator;    // used to free this in destroy()
} iree_hal_npu_event_t;

static const iree_hal_event_vtable_t iree_hal_npu_event_vtable;

static iree_hal_npu_event_t* iree_hal_npu_event_cast(
    iree_hal_event_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_npu_event_vtable);
  return (iree_hal_npu_event_t*)base_value;
}

iree_status_t iree_hal_npu_event_create(
    iree_hal_queue_affinity_t queue_affinity, iree_hal_event_flags_t flags,
    iree_allocator_t host_allocator, iree_hal_event_t** out_event) {
  IREE_ASSERT_ARGUMENT(out_event);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_event = NULL;

  iree_hal_npu_event_t* event = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*event), (void**)&event));
  iree_hal_resource_initialize(&iree_hal_npu_event_vtable,
                               &event->resource);
  event->host_allocator = host_allocator;

  *out_event = (iree_hal_event_t*)event;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_npu_event_destroy(iree_hal_event_t* base_event) {
  iree_hal_npu_event_t* event = iree_hal_npu_event_cast(base_event);
  iree_allocator_t host_allocator = event->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(host_allocator, event);
  IREE_TRACE_ZONE_END(z0);
}

static const iree_hal_event_vtable_t iree_hal_npu_event_vtable = {
    .destroy = iree_hal_npu_event_destroy,
};
