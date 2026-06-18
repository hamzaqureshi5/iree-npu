// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// =============================================================================
// NPU Driver Registration — factory registration with IREE's driver registry
// =============================================================================
//
// WHAT THIS FILE DOES
// --------------------
// This file is the "front door" for the npu runtime driver.  It registers
// a factory with IREE's global driver registry so that, when a user requests
// "--device=npu", IREE knows how to find and create the driver.
//
// HOW THE DRIVER REGISTRY WORKS
// --------------------------------
// IREE has a global `iree_hal_driver_registry_t` that holds a list of
// registered factories.  Each factory has two callbacks:
//
//   enumerate()  — returns a list of driver names this factory can provide.
//                  IREE calls this to list all available backends.
//
//   try_create() — given a requested driver name, creates the driver or
//                  returns IREE_STATUS_UNAVAILABLE if this factory doesn't
//                  handle that name.
//
// Multiple factories can be registered (one per backend: npu, cuda, hip,
// local_sync, ...).  When the user requests a device by name, IREE iterates
// all registered factories and calls try_create() on each until one succeeds.
//
// HOW THIS FILE IS CONNECTED TO THE BUILD
// ------------------------------------------
// `CMakeLists.txt` in the parent directory conditionally adds
// `iree::hal::drivers::npu::registration` to `_INIT_INTERNAL_DEPS`.
// That list feeds into the `drivers` library which contains `init.c`.
// `init.c` is generated/hand-coded to call `iree_hal_npu_driver_module_register()`
// when the npu driver is enabled — so the factory gets registered at
// runtime startup automatically.
//
// HOW TO EXTEND
// --------------
// If you rename the driver, update:
//   1. enumerate(): change IREE_SVL("npu") and IREE_SVL("Emulated NPU...")
//   2. try_create(): update the IREE_SV("npu") string match
//   3. CMakeLists.txt: update the registration target name
//   4. NPUTarget.cpp: getLegacyDefaultDeviceID()

#include "iree/hal/drivers/npu/registration/driver_module.h"

#include "iree/base/api.h"
#include "iree/hal/drivers/npu/api.h"

//===----------------------------------------------------------------------===//
// Factory callbacks
//===----------------------------------------------------------------------===//

// Returns the list of driver names this factory provides.
// We provide exactly one driver: "npu".
// IREE uses the `full_name` for display in --list_drivers output.
static iree_status_t iree_hal_npu_driver_factory_enumerate(
    void* self, iree_host_size_t* out_driver_info_count,
    const iree_hal_driver_info_t** out_driver_infos) {
  // Static storage — this data lives forever, no heap allocation needed.
  static const iree_hal_driver_info_t default_driver_info = {
      .driver_name = IREE_SVL("npu"),
      .full_name   = IREE_SVL("Emulated NPU (C ISA simulator)"),
  };
  *out_driver_info_count = 1;
  *out_driver_infos = &default_driver_info;
  return iree_ok_status();
}

// Attempts to create the driver if `driver_name` matches "npu".
// Returns IREE_STATUS_UNAVAILABLE (not an error) if the name doesn't match —
// that tells the registry to try the next registered factory.
static iree_status_t iree_hal_npu_driver_factory_try_create(
    void* self, iree_string_view_t driver_name, iree_allocator_t host_allocator,
    iree_hal_driver_t** out_driver) {
  if (!iree_string_view_equal(driver_name, IREE_SV("npu"))) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no driver '%.*s' is provided by this factory",
                            (int)driver_name.size, driver_name.data);
  }

  // Initialize options to defaults and create the driver.
  iree_hal_npu_driver_options_t options;
  iree_hal_npu_driver_options_initialize(&options);

  return iree_hal_npu_driver_create(driver_name, &options, host_allocator,
                                        out_driver);
}

//===----------------------------------------------------------------------===//
// Module registration entry point
//===----------------------------------------------------------------------===//

// Called by the generated init.c at startup to register our factory.
// After this returns, "--device=npu" is available everywhere IREE looks for
// a device (iree-run-module, iree-benchmark-module, C API, Python bindings ...).
IREE_API_EXPORT iree_status_t iree_hal_npu_driver_module_register(
    iree_hal_driver_registry_t* registry) {
  // The factory struct is static — it lives for the entire process lifetime.
  // `self` is a user data pointer that the factory callbacks receive; we don't
  // need any state here so it's NULL.
  static const iree_hal_driver_factory_t factory = {
      .self       = NULL,
      .enumerate  = iree_hal_npu_driver_factory_enumerate,
      .try_create = iree_hal_npu_driver_factory_try_create,
  };
  return iree_hal_driver_registry_register_factory(registry, &factory);
}
