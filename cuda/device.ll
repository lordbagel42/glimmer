; The device side of `cuda.Gpu` in src/device.blood. `glimmer ptx` links this file into every kernel module.
; A Blood slice is (pointer, length), and a record is a pointer to it.
target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare void @llvm.nvvm.barrier0() convergent
declare float @llvm.fma.f32(float, float, float)
declare void @llvm.trap() noreturn

%Quad = type { i32, i32, i32, i32 }
%Pair = type { i32, i32 }

@blood_cuda_shared = internal addrspace(3) global [16384 x i8] undef, align 16

define i32 @blood_cuda_thread() alwaysinline {
  %r = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  ret i32 %r
}
define i32 @blood_cuda_threads() alwaysinline {
  %r = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  ret i32 %r
}
define i32 @blood_cuda_block_x() alwaysinline {
  %r = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  ret i32 %r
}
define i32 @blood_cuda_block_y() alwaysinline {
  %r = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  ret i32 %r
}
define void @blood_cuda_barrier() alwaysinline convergent {
  call void @llvm.nvvm.barrier0()
  ret void
}
define float @blood_cuda_fma(float %a, float %b, float %c) alwaysinline {
  %r = call float @llvm.fma.f32(float %a, float %b, float %c)
  ret float %r
}

; Traps unless the `size` bytes at `at` are in bounds and aligned to `size`. `size` is a power of 2.
define internal void @check(i64 %at, i64 %size, i64 %len) alwaysinline {
  %mask = sub i64 %size, 1
  %low = and i64 %at, %mask
  %aligned = icmp eq i64 %low, 0
  %fits = icmp ule i64 %size, %len
  %last = sub i64 %len, %size
  %before = icmp ule i64 %at, %last
  %inside = and i1 %fits, %before
  %ok = and i1 %inside, %aligned
  br i1 %ok, label %good, label %bad
bad:
  call void @llvm.trap()
  unreachable
good:
  ret void
}
define internal ptr addrspace(3) @shared(i32 %at, i64 %size) alwaysinline {
  %wide = zext i32 %at to i64
  call void @check(i64 %wide, i64 %size, i64 16384)
  %p = getelementptr i8, ptr addrspace(3) @blood_cuda_shared, i64 %wide
  ret ptr addrspace(3) %p
}
define i32 @blood_cuda_shared_load(i32 %at) alwaysinline {
  %p = call ptr addrspace(3) @shared(i32 %at, i64 4)
  %r = load i32, ptr addrspace(3) %p, align 4
  ret i32 %r
}
define void @blood_cuda_shared_store(i32 %at, i32 %value) alwaysinline {
  %p = call ptr addrspace(3) @shared(i32 %at, i64 4)
  store i32 %value, ptr addrspace(3) %p, align 4
  ret void
}
define void @blood_cuda_shared_copy16(i32 %at, ptr %from, i64 %len, i64 %index) alwaysinline {
  %p = call ptr addrspace(3) @shared(i32 %at, i64 16)
  call void @check(i64 %index, i64 16, i64 %len)
  %q = getelementptr i8, ptr %from, i64 %index
  %address = ptrtoint ptr %q to i64
  call void @check(i64 %address, i64 16, i64 -1)
  %v = load <4 x i32>, ptr %q, align 16
  store <4 x i32> %v, ptr addrspace(3) %p, align 16
  ret void
}
define i32 @blood_cuda_atomic_add(ptr %p, i64 %len, i64 %index, i32 %value) alwaysinline {
  %inside = icmp ult i64 %index, %len
  br i1 %inside, label %good, label %bad
bad:
  call void @llvm.trap()
  unreachable
good:
  %q = getelementptr i32, ptr %p, i64 %index
  %old = atomicrmw add ptr %q, i32 %value monotonic
  ret i32 %old
}

define void @blood_cuda_ldmatrix_x4(i32 %at, ptr %out) alwaysinline convergent {
  %p = call ptr addrspace(3) @shared(i32 %at, i64 16)
  %a = ptrtoint ptr addrspace(3) %p to i32
  %r = call { i32, i32, i32, i32 } asm sideeffect "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r"(i32 %a) convergent
  store { i32, i32, i32, i32 } %r, ptr %out, align 4
  ret void
}
define void @blood_cuda_ldmatrix_x2(i32 %at, ptr %out) alwaysinline convergent {
  %p = call ptr addrspace(3) @shared(i32 %at, i64 16)
  %a = ptrtoint ptr addrspace(3) %p to i32
  %r = call { i32, i32 } asm sideeffect "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0,$1}, [$2];", "=r,=r,r"(i32 %a) convergent
  store { i32, i32 } %r, ptr %out, align 4
  ret void
}
define void @blood_cuda_mma_s8(ptr %a, ptr %b, ptr %c) alwaysinline convergent {
  %av = load %Quad, ptr %a, align 4
  %a0 = extractvalue %Quad %av, 0
  %a1 = extractvalue %Quad %av, 1
  %a2 = extractvalue %Quad %av, 2
  %a3 = extractvalue %Quad %av, 3
  %bv = load %Pair, ptr %b, align 4
  %b0 = extractvalue %Pair %bv, 0
  %b1 = extractvalue %Pair %bv, 1
  %cv = load %Quad, ptr %c, align 4
  %c0 = extractvalue %Quad %cv, 0
  %c1 = extractvalue %Quad %cv, 1
  %c2 = extractvalue %Quad %cv, 2
  %c3 = extractvalue %Quad %cv, 3
  %r = call { i32, i32, i32, i32 } asm sideeffect "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};", "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r"(i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %b0, i32 %b1, i32 %c0, i32 %c1, i32 %c2, i32 %c3) convergent
  store { i32, i32, i32, i32 } %r, ptr %c, align 4
  ret void
}
