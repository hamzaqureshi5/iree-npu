// RUN: iree-opt --split-input-file --iree-hal-transformation-pipeline %s | FileCheck %s

// NPU compiler backend lit test.
//
// Runs the full HAL transformation pipeline on a single linalg.matmul dispatch
// and checks that:
//   1. A hal.executable is produced.
//   2. It contains a hal.executable.binary with format "npu-npu-fb".
//   3. The binary carries a non-empty `data` blob (serialized FlatBuffer with
//      the NPU instruction stream).

module attributes {
  hal.device.targets = [
    #hal.device.target<"npu", [
      #hal.executable.target<"npu", "npu-npu-fb">
    ]> : !hal.device
  ]
} {

stream.executable public @matmul_dispatch_0 {
  stream.executable.export @matmul_dispatch_0 workgroups() -> (index, index, index) {
    %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
    stream.return %x, %y, %z : index, index, index
  }
  builtin.module {
    func.func @matmul_dispatch_0(%arg0_binding: !stream.binding, %arg1_binding: !stream.binding, %arg2_binding: !stream.binding) {
      %c0 = arith.constant 0 : index
      %arg0 = stream.binding.subspan %arg0_binding[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8xf32>>
      %arg1 = stream.binding.subspan %arg1_binding[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x16xf32>>
      %arg2 = stream.binding.subspan %arg2_binding[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x16xf32>>
      %0 = tensor.empty() : tensor<4x16xf32>
      %1 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8xf32>> -> tensor<4x8xf32>
      %2 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [8, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x16xf32>> -> tensor<8x16xf32>
      %3 = linalg.matmul ins(%1, %2 : tensor<4x8xf32>, tensor<8x16xf32>) outs(%0 : tensor<4x16xf32>) -> tensor<4x16xf32>
      iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0, 0], sizes = [4, 16], strides = [1, 1] : tensor<4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x16xf32>>
      return
    }
  }
}

}

// CHECK:      hal.executable public @matmul_dispatch_0
// CHECK:        hal.executable.binary public
// CHECK-SAME:     data = dense
// CHECK-SAME:     format = "npu-npu-fb"
