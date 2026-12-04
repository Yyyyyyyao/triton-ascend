# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import sys

import pytest
import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


def require_a5():
    name = torch.npu.get_device_properties(0).name
    if "950" not in name and "910_95" not in name:
        pytest.skip("packed bool storage currently targets Ascend950")


def unpack_reference(packed):
    data = packed.cpu().to(torch.int32)
    bits = torch.arange(8, dtype=torch.int32)
    return ((data[..., None] >> bits) & 1).bool().flatten(-2)


def pack_reference(dense):
    groups = dense.reshape(*dense.shape[:-1], dense.shape[-1] // 8, 8)
    weights = 1 << torch.arange(8, dtype=torch.int32)
    return (groups.to(torch.int32) * weights).sum(-1).to(torch.uint8)


@triton.jit
def extended_load(Packed, Output, Q, K, L, R, ROW_BYTES: tl.constexpr,
                  BN: tl.constexpr, MASK_KIND: tl.constexpr,
                  PADDING: tl.constexpr, CACHE: tl.constexpr,
                  EVICTION: tl.constexpr):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    rows = tl.arange(0, 4)[:, None]
    cols = tl.arange(0, BN)[None, :]
    valid = (rows < Q) & (cols < K)
    if MASK_KIND == "interval":
        valid = valid & (cols >= L) & (cols < R)
    elif MASK_KIND == "equal":
        valid = valid & (cols == L)
    elif MASK_KIND == "triangle":
        valid = valid & (cols <= rows + L)
    elif MASK_KIND == "holes":
        valid = valid & ((cols & 1) == 0)
    ptrs = bits + rows * (ROW_BYTES * 8) + cols
    if PADDING == "omit":
        keep = tl.load(ptrs, mask=valid, cache_modifier=CACHE,
                       eviction_policy=EVICTION)
    elif PADDING == "false":
        keep = tl.load(ptrs, mask=valid, other=False, cache_modifier=CACHE,
                       eviction_policy=EVICTION)
    elif PADDING == "true":
        keep = tl.load(ptrs, mask=valid, other=True, cache_modifier=CACHE,
                       eviction_policy=EVICTION)
    else:
        other = (cols & 1) == 0
        keep = tl.load(ptrs, mask=valid, other=other, cache_modifier=CACHE,
                       eviction_policy=EVICTION)
    tl.store(Output + rows * BN + cols, keep.to(tl.int8))


@pytest.mark.parametrize("block_n", [64, 128])
@pytest.mark.parametrize("kind", ["prefix", "interval", "equal", "triangle", "holes"])
@pytest.mark.parametrize("padding", ["omit", "false", "true", "tensor"])
def test_packed_bool_load_masks(block_n, kind, padding):
    require_a5()
    q, k = 3, min(75, block_n - 7)
    row_bytes = triton.cdiv(k, 8)
    packed = torch.randint(0, 256, (q, row_bytes), device="npu", dtype=torch.int32).to(torch.uint8)
    out = torch.empty((4, block_n), device="npu", dtype=torch.int8)
    extended_load[(1,)](packed, out, q, k, 9, k - 3, row_bytes, block_n,
                        kind, padding, ".cg", "evict_first",
                        num_warps=4, compile_mode="simd",
                        enable_dynamic_cv_pipeline=True)
    rows = torch.arange(4)[:, None]
    cols = torch.arange(block_n)[None, :]
    valid = (rows < q) & (cols < k)
    if kind == "interval":
        valid &= (cols >= 9) & (cols < k - 3)
    elif kind == "equal":
        valid &= cols == 9
    elif kind == "triangle":
        valid &= cols <= rows + 9
    elif kind == "holes":
        valid &= (cols & 1) == 0
    if padding == "tensor":
        expected = ((cols & 1) == 0).expand(4, block_n).clone()
    else:
        expected = torch.full((4, block_n), padding == "true", dtype=torch.bool)
    source = torch.zeros((4, block_n), dtype=torch.bool)
    source[:q, :k] = unpack_reference(packed)[:, :k]
    expected[valid] = source[valid]
    torch.testing.assert_close(out.cpu(), expected.to(torch.int8), rtol=0, atol=0)


@pytest.mark.parametrize("index", [-1, 128, 200])
@pytest.mark.parametrize("padding", ["false", "true"])
def test_packed_bool_empty_equality(index, padding):
    require_a5()
    packed = torch.full((3, 16), 0xA5, device="npu", dtype=torch.uint8)
    out = torch.empty((4, 128), device="npu", dtype=torch.int8)
    extended_load[(1,)](packed, out, 3, 128, index, 128, 16, 128,
                        "equal", padding, "", "", compile_mode="simd")
    expected = torch.full((4, 128), int(padding == "true"), dtype=torch.int8)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@triton.jit
def signed_block_load(Packed, Output, Q, K, ROW_START, COL_START,
                      ROW_BYTES: tl.constexpr, BN: tl.constexpr,
                      ZERO_PADDING: tl.constexpr):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    block = tl.make_block_ptr(bits, (Q, K), (ROW_BYTES * 8, 1),
                              (ROW_START, COL_START), (4, BN), (1, 0))
    if ZERO_PADDING:
        keep = tl.load(block, boundary_check=(0, 1), padding_option="zero")
    else:
        keep = tl.load(block, boundary_check=(0, 1))
    rows = tl.arange(0, 4)[:, None]
    cols = tl.arange(0, BN)[None, :]
    tl.store(Output + rows * BN + cols, keep.to(tl.int8))


@pytest.mark.parametrize("block_n", [64, 128])
@pytest.mark.parametrize("offsets", [(0, -13), (-1, -8), (-1, -3), (3, 8), (5, 80)])
@pytest.mark.parametrize("zero_padding", [False, True])
def test_packed_bool_signed_block_load(block_n, offsets, zero_padding):
    require_a5()
    q, k, row_bytes = 5, 75, 10
    packed = torch.randint(0, 256, (q, row_bytes), device="npu", dtype=torch.int32).to(torch.uint8)
    out = torch.empty((4, block_n), device="npu", dtype=torch.int8)
    row_start, col_start = offsets
    signed_block_load[(1,)](packed, out, q, k, row_start, col_start,
                            row_bytes, block_n, zero_padding,
                            compile_mode="simd", enable_dynamic_cv_pipeline=True)
    rows = row_start + torch.arange(4)[:, None]
    cols = col_start + torch.arange(block_n)[None, :]
    valid = (rows >= 0) & (rows < q) & (cols >= 0) & (cols < k)
    source = unpack_reference(packed)
    expected = source[rows.clamp(0, q - 1), cols.clamp(0, k - 1)].to(torch.int8)
    if zero_padding:
        expected[~valid] = 0
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    else:
        # Empty padding leaves inactive values undefined by Triton.
        torch.testing.assert_close(out.cpu()[valid], expected[valid], rtol=0, atol=0)


@triton.jit
def signed_block_store(Input, Packed, Q, K, ROW_START, COL_START,
                       ROW_BYTES: tl.constexpr, BN: tl.constexpr):
    rows = tl.arange(0, 4)[:, None]
    cols = tl.arange(0, BN)[None, :]
    keep = tl.load(Input + rows * BN + cols) > 0
    bits = (Packed + 16).to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    block = tl.make_block_ptr(bits, (Q, K), (ROW_BYTES * 8, 1),
                              (ROW_START, COL_START), (4, BN), (1, 0))
    tl.store(block, keep, boundary_check=(0, 1), cache_modifier=".wb",
              eviction_policy="evict_last")


@pytest.mark.parametrize("block_n", [64, 128])
@pytest.mark.parametrize("offsets", [(0, -13), (-1, -8), (-1, -3), (3, 8), (5, 80)])
def test_packed_bool_signed_block_store(block_n, offsets):
    require_a5()
    q, k, row_bytes = 5, 75, 10
    packed = torch.full((16 + q * row_bytes + 37,), 0xA5,
                        device="npu", dtype=torch.uint8)
    values = torch.randint(-3, 4, (4, block_n), device="npu", dtype=torch.int32)
    row_start, col_start = offsets
    signed_block_store[(1,)](values, packed, q, k, row_start, col_start,
                             row_bytes, block_n, compile_mode="simd",
                             enable_dynamic_cv_pipeline=True)
    initial = torch.full((q, row_bytes), 0xA5, dtype=torch.uint8)
    expected_bits = unpack_reference(initial)
    source = values.cpu() > 0
    for row in range(4):
        for col in range(block_n):
            r, c = row_start + row, col_start + col
            if 0 <= r < q and 0 <= c < k:
                expected_bits[r, c] = source[row, col]
    expected = torch.full((16 + q * row_bytes + 37,), 0xA5, dtype=torch.uint8)
    expected[16:16 + q * row_bytes] = pack_reference(expected_bits).flatten()
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)


@triton.jit
def pointer_views(First, Second, Output, Choice, MODE: tl.constexpr):
    a = First.to(tl.pointer_type(tl.int1))
    b = Second.to(tl.pointer_type(tl.int1))
    al.compile_hint(a, "packed_bool")
    al.compile_hint(b, "packed_bool")
    if MODE == "if" or MODE == "if_offset":
        if Choice > 0:
            base = b + (11 if MODE == "if_offset" else 0)
        else:
            base = a + (3 if MODE == "if_offset" else 0)
    elif MODE == "select_offset":
        base = tl.where(Choice > 0, b + 11, a + 3)
    else:
        base = tl.where(Choice > 0, b, a)
    if MODE == "reshape":
        ptrs = tl.reshape(base + tl.arange(0, 512), (4, 2, 64))
    elif MODE == "transpose":
        i = tl.arange(0, 2)[:, None, None]
        j = tl.arange(0, 4)[None, :, None]
        col = tl.arange(0, 64)[None, None, :]
        ptrs = tl.trans(base + i * 256 + j * 64 + col, 1, 0, 2)
    elif MODE == "if_tensor_offset" or MODE == "select_tensor_offset":
        rows = tl.arange(0, 4)[:, None]
        cols = tl.arange(0, 128)[None, :]
        first = a + rows * 128 + cols + 3
        second = b + rows * 128 + cols + 11
        if MODE == "if_tensor_offset":
            if Choice > 0:
                ptrs = second
            else:
                ptrs = first
        else:
            ptrs = tl.where(Choice > 0, second, first)
    else:
        rows = tl.arange(0, 4)[:, None]
        cols = tl.arange(0, 128)[None, :]
        ptrs = base + rows * 128 + cols
    keep = tl.load(ptrs)
    keep = tl.reshape(keep, (512,))
    tl.store(Output + tl.arange(0, 512), keep.to(tl.int8))


@pytest.mark.parametrize("mode", ["if", "select", "if_offset", "select_offset", "if_tensor_offset", "select_tensor_offset", "reshape", "transpose"])
@pytest.mark.parametrize("choice", [-2, 2])
def test_packed_bool_pointer_views(mode, choice):
    require_a5()
    a = torch.randint(0, 256, (5, 16), device="npu", dtype=torch.int32).to(torch.uint8)
    b = torch.randint(0, 256, (5, 16), device="npu", dtype=torch.int32).to(torch.uint8)
    out = torch.empty((512,), device="npu", dtype=torch.int8)
    pointer_views[(1,)](a, b, out, choice, mode, compile_mode="simd")
    expected = unpack_reference(b if choice > 0 else a).reshape(-1)
    start = (11 if choice > 0 else 3) if mode.endswith("_offset") else 0
    expected = expected[start:start + 512]
    if mode == "transpose":
        expected = expected.reshape(2, 4, 64).permute(1, 0, 2)
    torch.testing.assert_close(out.cpu(), expected.reshape(-1).to(torch.int8), rtol=0, atol=0)


@triton.jit
def volatile_reload(Packed, Output):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    byte_cols = tl.arange(0, 16)
    cols = tl.arange(0, 128)
    tl.store(Packed + byte_cols, tl.full((16,), 0x55, tl.uint8))
    tl.debug_barrier()
    first = tl.load(bits + cols, volatile=True, cache_modifier=".cv")
    tl.store(Output + cols, first.to(tl.int8))
    tl.debug_barrier()
    tl.store(Packed + byte_cols, tl.full((16,), 0xAA, tl.uint8))
    tl.debug_barrier()
    second = tl.load(bits + cols, volatile=True)
    tl.store(Output + 128 + cols, second.to(tl.int8))


def test_packed_bool_volatile_reload():
    require_a5()
    packed = torch.empty((16,), device="npu", dtype=torch.uint8)
    out = torch.empty((256,), device="npu", dtype=torch.int8)
    volatile_reload[(1,)](packed, out, compile_mode="simd",
                          enable_dynamic_cv_pipeline=True)
    cols = torch.arange(128)
    expected = torch.cat(((cols & 1) == 0, (cols & 1) != 0)).to(torch.int8)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)



@triton.jit
def shifted_program_store(Packed):
    program = tl.program_id(0)
    cols = tl.arange(0, 8)
    bits = (Packed + 16).to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    # Each program owns three logical bits. Neighbors share physical bytes.
    keep = ((program + cols) & 1) == 0
    tl.store(bits + program * 3 + cols, keep, mask=cols < 3)


@pytest.mark.parametrize("programs", [9, 97])
def test_packed_bool_shifted_shared_byte_store(programs):
    require_a5()
    count = programs * 3
    byte_count = triton.cdiv(count, 8)
    raw = torch.full((16 + byte_count + 37,), 0xA5, device="npu", dtype=torch.uint8)
    shifted_program_store[(programs,)](raw, compile_mode="simd")
    expected = unpack_reference(torch.full((byte_count,), 0xA5, dtype=torch.uint8))
    for program in range(programs):
        expected[program * 3:program * 3 + 3] = ((program + torch.arange(3)) & 1) == 0
    # pack_reference requires full byte groups; it also checks untouched tail bits.
    expected_bytes = pack_reference(expected)
    result = raw.cpu()
    torch.testing.assert_close(result[:16], torch.full((16,), 0xA5, dtype=torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(result[16:16 + byte_count], expected_bytes, rtol=0, atol=0)
    torch.testing.assert_close(result[16 + byte_count:], torch.full((37,), 0xA5, dtype=torch.uint8), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
