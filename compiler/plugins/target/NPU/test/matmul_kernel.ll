; LLVM IR that NPUELFEmitter::buildELF() generates for a matmul entry point.
; Compile to NPU assembly to verify @npu.matmul lowers to the MATMUL instruction:
;
;   llc -march=npu -filetype=asm matmul_kernel.ll -o matmul_kernel.s
;   cat matmul_kernel.s

target triple = "npu-unknown-unknown"

declare void @npu.matmul(i32, i32, i32)

; Kernel entry: r0=lhs_ptr, r1=rhs_ptr, r2=out_ptr (NPU device addresses)
define void @matmul_dispatch_0(i32 %r0, i32 %r1, i32 %r2) {
entry:
  ; Call convention: @npu.matmul(out, lhs, rhs)
  call void @npu.matmul(i32 %r2, i32 %r0, i32 %r1)
  ret void
}
