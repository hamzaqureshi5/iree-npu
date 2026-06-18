// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Channel — collective communication stub (unimplemented)
// =============================================================================
//
// WHAT A CHANNEL IS IN IREE
// ---------------------------
// A channel represents a group of devices participating in collective
// operations (all-reduce, broadcast, all-gather, ...), like an NCCL/MPI
// communicator.  query() returns this device's rank and the group size;
// split() partitions the group into sub-groups.
//
// WHY THESE RETURN UNIMPLEMENTED
// --------------------------------
// NPU is a single, standalone virtual device.  There is no multi-device
// group to communicate within, so collective operations have no meaning here.
// We still provide a channel OBJECT (create succeeds) because some IREE code
// paths construct a default channel unconditionally; but any actual collective
// query/split returns UNIMPLEMENTED.
//
// HOW TO MAKE IT REAL
// --------------------
// Wire query()/split() to a collective backend (NCCL, RCCL, custom transport)
// and implement the collective() command in command_buffer.c.

#include "iree/hal/drivers/npu/channel.h"

typedef struct iree_hal_npu_channel_t {
  iree_hal_resource_t resource;        // HAL header (vtable + ref count)
  iree_allocator_t host_allocator;     // used to free this in destroy()
  iree_hal_channel_t* parent_channel;  // group this was split from (unused)
} iree_hal_npu_channel_t;

static const iree_hal_channel_vtable_t iree_hal_npu_channel_vtable;

static iree_hal_npu_channel_t* iree_hal_npu_channel_cast(
    iree_hal_channel_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_npu_channel_vtable);
  return (iree_hal_npu_channel_t*)base_value;
}

iree_status_t iree_hal_npu_channel_create(
    iree_hal_channel_params_t params, iree_allocator_t host_allocator,
    iree_hal_channel_t** out_channel) {
  IREE_ASSERT_ARGUMENT(out_channel);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_channel = NULL;

  iree_hal_npu_channel_t* channel = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*channel),
                                (void**)&channel));
  iree_hal_resource_initialize(&iree_hal_npu_channel_vtable,
                               &channel->resource);
  channel->host_allocator = host_allocator;
  channel->parent_channel = NULL;

  *out_channel = (iree_hal_channel_t*)channel;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_npu_channel_destroy(
    iree_hal_channel_t* base_channel) {
  iree_hal_npu_channel_t* channel =
      iree_hal_npu_channel_cast(base_channel);
  iree_allocator_t host_allocator = channel->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_channel_release(channel->parent_channel);
  iree_allocator_free(host_allocator, channel);
  IREE_TRACE_ZONE_END(z0);
}

// split() partitions the group into sub-groups (like MPI_Comm_split).
// Note the vtable signature includes an iree_hal_channel_flags_t parameter.
// Single-device backend: collectives are unsupported.
static iree_status_t iree_hal_npu_channel_split(
    iree_hal_channel_t* base_channel, int32_t color, int32_t key,
    iree_hal_channel_flags_t flags, iree_hal_channel_t** out_split_channel) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "npu: collectives not implemented");
}

// query_rank_and_count() returns void in the vtable, so it can't report an
// error.  As a single standalone device we report rank 0 of a group of 1 —
// the trivial "communicator of one" that requires no actual communication.
static void iree_hal_npu_channel_query_rank_and_count(
    const iree_hal_channel_t* base_channel, int32_t* out_rank,
    int32_t* out_count) {
  *out_rank = 0;
  *out_count = 1;
}

static const iree_hal_channel_vtable_t iree_hal_npu_channel_vtable = {
    .destroy = iree_hal_npu_channel_destroy,
    .split = iree_hal_npu_channel_split,
    .query_rank_and_count = iree_hal_npu_channel_query_rank_and_count,
};
