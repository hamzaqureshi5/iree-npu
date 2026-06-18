func.func @matmul(%lhs: tensor<2x2xi32>, %rhs: tensor<2x2xi32>) -> tensor<2x2xi32> {
  %init = tensor.empty() : tensor<2x2xi32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<2x2xi32>, tensor<2x2xi32>)
                          outs(%init : tensor<2x2xi32>) -> tensor<2x2xi32>
  return %result : tensor<2x2xi32>
}
