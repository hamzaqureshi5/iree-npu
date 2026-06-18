// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Driver — device enumeration and creation
// =============================================================================
//
// WHAT A DRIVER IS IN IREE
// --------------------------
// In IREE's HAL, a `driver` is a factory that knows how to:
//   1. List the available physical or logical devices it manages.
//   2. Create a `device` object for a specific device from that list.
//
// For a real NPU, the driver would query the OS (via a kernel module or vendor
// SDK) to discover hardware:
//   - On Linux: open /dev/npu0, /dev/npu1, ...
//   - On Android: use vendor HAL service
//   - On Windows: enumerate D3D12 adapters
// For NPU, there is always exactly one virtual device: "npu:0".
//
// DRIVER vs. DEVICE
// ------------------
// Driver                            Device
// --------------------------------  --------------------------------
// Singleton per backend             One object per physical instance
// Enumerates available hardware     Manages a single piece of hardware
// Creates device objects            Owns allocators, semaphores, queues
// Lives for the lifetime of the     Ref-counted; released when unused
// driver module
//
// HOW CREATION FLOWS
// -------------------
// 1. iree_hal_npu_driver_module_register() registers the factory.
// 2. When a user requests "--device=npu", IREE calls factory.try_create().
// 3. try_create() calls iree_hal_npu_driver_create() (us).
// 4. The user calls driver->query_available_devices() to enumerate.
// 5. The user calls driver->create_device_by_id() passing device 0.
// 6. We call iree_hal_npu_device_create() → device.c.

#include "iree/hal/drivers/npu/driver.h"

#include "iree/hal/drivers/npu/api.h"

//===----------------------------------------------------------------------===//
// Options initialization
//===----------------------------------------------------------------------===//

// Initialize driver options to safe defaults.
// Currently there are no meaningful options — this is a placeholder for future
// configuration (e.g. memory limits, thread counts).
IREE_API_EXPORT void iree_hal_npu_driver_options_initialize(
    iree_hal_npu_driver_options_t* out_options) {
  memset(out_options, 0, sizeof(*out_options));
  iree_hal_npu_device_options_initialize(
      &out_options->default_device_options);
}

//===----------------------------------------------------------------------===//
// Internal struct definition
//===----------------------------------------------------------------------===//

// Constant device ID for our single virtual device.
#define IREE_HAL_NPU_DEVICE_ID_DEFAULT 0

// The driver struct contains:
//   - `resource`       : HAL header (vtable + ref count)
//   - `host_allocator` : used to free `this` and to clone device_infos
//   - `identifier`     : the driver name string (e.g. "npu")
//   - `options`        : default options passed to device_create
//
// The identifier string is stored inline after this struct (trailing bytes)
// to avoid a separate heap allocation.  `iree_string_view_append_to_buffer()`
// copies the string bytes and updates `identifier.data` to point into them.
typedef struct iree_hal_npu_driver_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  iree_string_view_t identifier;
  iree_hal_npu_driver_options_t options;
  // Identifier string bytes stored inline here (sizeof(*driver) + identifier.size)
} iree_hal_npu_driver_t;

static const iree_hal_driver_vtable_t iree_hal_npu_driver_vtable;

static iree_hal_npu_driver_t* iree_hal_npu_driver_cast(
    iree_hal_driver_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_npu_driver_vtable);
  return (iree_hal_npu_driver_t*)base_value;
}

//===----------------------------------------------------------------------===//
// Create / destroy
//===----------------------------------------------------------------------===//

IREE_API_EXPORT iree_status_t iree_hal_npu_driver_create(
    iree_string_view_t identifier,
    const iree_hal_npu_driver_options_t* options,
    iree_allocator_t host_allocator, iree_hal_driver_t** out_driver) {
  IREE_ASSERT_ARGUMENT(options);
  IREE_ASSERT_ARGUMENT(out_driver);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_driver = NULL;

  // Allocate struct + trailing identifier bytes in one shot.
  iree_hal_npu_driver_t* driver = NULL;
  iree_host_size_t total_size = sizeof(*driver) + identifier.size;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, total_size, (void**)&driver));

  iree_hal_resource_initialize(&iree_hal_npu_driver_vtable,
                               &driver->resource);
  driver->host_allocator = host_allocator;
  // Copy identifier string into the trailing bytes and point driver->identifier
  // to them.
  iree_string_view_append_to_buffer(
      identifier, &driver->identifier,
      (char*)driver + total_size - identifier.size);
  memcpy(&driver->options, options, sizeof(*options));

  *out_driver = (iree_hal_driver_t*)driver;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_npu_driver_destroy(iree_hal_driver_t* base_driver) {
  iree_hal_npu_driver_t* driver = iree_hal_npu_driver_cast(base_driver);
  iree_allocator_t host_allocator = driver->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(host_allocator, driver);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Device enumeration
//===----------------------------------------------------------------------===//

// Returns a list of available devices.  For a real backend this would probe
// the hardware (e.g. enumerate PCI devices or query a vendor SDK).
// We always return exactly one virtual device with ID 0 and name "npu:0".
//
// WHY CLONE INTO host_allocator?
// The caller owns the returned array and will free it via host_allocator.
// We can't return a pointer to the static `device_infos` array without
// the caller freeing stack memory.  `iree_allocator_clone` does a heap copy.
static iree_status_t iree_hal_npu_driver_query_available_devices(
    iree_hal_driver_t* base_driver, iree_allocator_t host_allocator,
    iree_host_size_t* out_device_info_count,
    iree_hal_device_info_t** out_device_infos) {
  static const iree_hal_device_info_t device_infos[1] = {
      {
          .device_id = IREE_HAL_NPU_DEVICE_ID_DEFAULT,
          .name = iree_string_view_literal("npu:0"),
      },
  };
  *out_device_info_count = IREE_ARRAYSIZE(device_infos);
  return iree_allocator_clone(
      host_allocator,
      iree_make_const_byte_span(device_infos, sizeof(device_infos)),
      (void**)out_device_infos);
}

// Prints verbose device diagnostics (VRAM size, features, etc.).
// We leave this empty for now; in a real driver you'd print NPU model, FW
// version, memory capacity, supported data types, etc.
static iree_status_t iree_hal_npu_driver_dump_device_info(
    iree_hal_driver_t* base_driver, iree_hal_device_id_t device_id,
    iree_string_builder_t* builder) {
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Device creation
//===----------------------------------------------------------------------===//

// Both create_device_by_id and create_device_by_path create the same single
// virtual device.  We ignore the device_id / device_path parameters because
// there is only one device.  In a real backend, device_id would index into a
// list of discovered hardware, and device_path might be a filesystem path like
// "/dev/npu0".
static iree_status_t iree_hal_npu_driver_create_device_by_id(
    iree_hal_driver_t* base_driver, iree_hal_device_id_t device_id,
    iree_host_size_t param_count, const iree_string_pair_t* params,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  iree_hal_npu_driver_t* driver = iree_hal_npu_driver_cast(base_driver);
  iree_hal_npu_device_options_t options =
      driver->options.default_device_options;
  return iree_hal_npu_device_create(driver->identifier, &options,
                                        create_params, host_allocator,
                                        out_device);
}

static iree_status_t iree_hal_npu_driver_create_device_by_path(
    iree_hal_driver_t* base_driver, iree_string_view_t driver_name,
    iree_string_view_t device_path, iree_host_size_t param_count,
    const iree_string_pair_t* params,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  iree_hal_npu_driver_t* driver = iree_hal_npu_driver_cast(base_driver);
  iree_hal_npu_device_options_t options =
      driver->options.default_device_options;
  return iree_hal_npu_device_create(driver->identifier, &options,
                                        create_params, host_allocator,
                                        out_device);
}

//===----------------------------------------------------------------------===//
// vtable
//===----------------------------------------------------------------------===//

static const iree_hal_driver_vtable_t iree_hal_npu_driver_vtable = {
    .destroy = iree_hal_npu_driver_destroy,
    .query_available_devices =
        iree_hal_npu_driver_query_available_devices,
    .dump_device_info = iree_hal_npu_driver_dump_device_info,
    .create_device_by_id = iree_hal_npu_driver_create_device_by_id,
    .create_device_by_path = iree_hal_npu_driver_create_device_by_path,
};
