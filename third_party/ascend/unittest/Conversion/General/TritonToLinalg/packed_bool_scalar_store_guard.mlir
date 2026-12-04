// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -verify-each | FileCheck %s --check-prefix=LOWER
// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -add_dynamic_cv_pipeline="compile-on-910-95=true" -verify-each | FileCheck %s --check-prefix=PIPELINE

// Scalar store RMW must acquire the same scheduling guard as scalar loads,
// even when there is no packed load anywhere in the kernel.
// LOWER: module attributes {{.*}}hivm.packed_bool_volatile
// LOWER-LABEL: func.func @scalar_store_only
// LOWER-SAME: hivm.packed_bool_scalar_access
// LOWER: hivm.hir.sync_block_lock
// LOWER: scf.for
// LOWER: call @triton_indirect_load
// LOWER: call @triton_indirect_store
// LOWER: hivm.hir.sync_block_unlock
// PIPELINE: module attributes {{.*}}triton_ascend.dynamic_cv_pipeline.rc = 2 : i32
// PIPELINE-LABEL: func.func @scalar_store_only
// PIPELINE-SAME: hivm.packed_bool_scalar_access
// PIPELINE: hivm.hir.sync_block_lock
// PIPELINE: call @triton_indirect_store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @scalar_store_only(%dst: !tt.ptr<i8>, %input: tensor<64xi32>) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %three = arith.constant 3 : i32
    %start = tt.addptr %bits, %three : !tt.ptr<i1>, i32
    %base = tt.splat %start : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %zero = arith.constant dense<0> : tensor<64xi32>
    %keep = arith.cmpi sgt, %input, %zero : tensor<64xi32>
    tt.store %ptr, %keep {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }
}
