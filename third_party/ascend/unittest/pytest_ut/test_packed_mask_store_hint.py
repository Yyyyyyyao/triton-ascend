# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import pytest
import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _packed_mask_store(Input, Packed, Q: tl.constexpr, K, ROW_BYTES: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       USE_BLOCK_PTR: tl.constexpr, PAD_TAIL: tl.constexpr,
                       BYTE_START: tl.constexpr):
    bits = (Packed + BYTE_START).to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    row_start = tl.program_id(0) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)[:, None]
    cols = tl.arange(0, BLOCK_N)[None, :]
    values = tl.load(Input + rows * BLOCK_N + cols, mask=rows < Q, other=0)
    keep = values > 0
    write_columns = K
    if PAD_TAIL:
        write_columns = tl.cdiv(K, 8) * 8
        keep = tl.where(cols < K, keep, False)
    if USE_BLOCK_PTR:
        block = tl.make_block_ptr(bits, (Q, write_columns), (ROW_BYTES * 8, 1),
                                  (row_start, 0), (BLOCK_M, BLOCK_N), (1, 0))
        tl.store(block, keep, boundary_check=(0, 1))
    else:
        ptrs = bits + rows * (ROW_BYTES * 8) + cols
        valid = (rows < Q) & (cols < write_columns)
        tl.store(ptrs, keep, mask=valid)


@pytest.mark.parametrize("block_n", [64, 128, 256, 512])
@pytest.mark.parametrize("use_block_ptr", [False, True])
@pytest.mark.parametrize("shape", ["aligned", "tail_preserve", "tail_zero", "short", "empty"])
def test_packed_mask_store_hint(block_n, use_block_ptr, shape):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    q = 67
    k = block_n if shape == "aligned" else (5 if shape == "short" else block_n - 13)
    if shape == "empty":
        k = 0
    row_bytes = triton.cdiv(max(k, 1), 8) + 3
    prefix_bytes = 19
    sentinel = 0xA5
    packed = torch.full((prefix_bytes + q * row_bytes + 37,), sentinel,
                        device="npu", dtype=torch.uint8)
    values = torch.randint(-3, 4, (q, block_n), device="npu", dtype=torch.int32)
    pad_tail = shape == "tail_zero"
    expected_bits = torch.zeros((q, row_bytes, 8), device="npu", dtype=torch.bool)
    bit = torch.arange(8, device="npu", dtype=torch.int32)
    initial = torch.bitwise_and(torch.bitwise_right_shift(sentinel, bit), 1).bool()
    expected_bits[:] = initial
    expected_bits = expected_bits.reshape(q, row_bytes * 8)
    expected_bits[:, :k] = values[:, :k] > 0
    if pad_tail:
        expected_bits[:, k:triton.cdiv(k, 8) * 8] = False
    weights = 1 << bit
    groups = expected_bits.reshape(q, row_bytes, 8).to(torch.int32)
    expected_bytes = (groups * weights).sum(-1).to(torch.uint8)
    expected = torch.full_like(packed, sentinel)
    expected[prefix_bytes:prefix_bytes + q * row_bytes] = expected_bytes.reshape(-1)
    _packed_mask_store[(triton.cdiv(q, 32),)](
        values, packed, q, k, row_bytes, 32, block_n, use_block_ptr, pad_tail,
        prefix_bytes, num_warps=4, compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_store_cv(A, B, Packed, M: tl.constexpr, N: tl.constexpr,
                          K: tl.constexpr, BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * 32 + reduction[None, :],
                mask=rows[:, None] < M, other=0)
    b = tl.load(B + reduction[:, None] * N + cols[None, :],
                mask=cols[None, :] < N, other=0)
    score = tl.dot(a, b)
    keep = score > 0
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    ptrs = bits + rows[:, None] * (tl.cdiv(N, 8) * 8) + cols[None, :]
    tl.store(ptrs, keep, mask=(rows[:, None] < M) & (cols[None, :] < K))


@pytest.mark.parametrize("block_n", [64, 128, 256])
@pytest.mark.parametrize("tail", [False, True])
def test_packed_mask_store_hint_cv(block_n, tail):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    m, n = 256, block_n
    k = n - 13 if tail else n
    a = torch.randint(-2, 3, (m, 32), device="npu", dtype=torch.int32).to(torch.float16)
    b = torch.randint(-2, 3, (32, n), device="npu", dtype=torch.int32).to(torch.float16)
    packed = torch.full((m, n // 8), 0xA5, device="npu", dtype=torch.uint8)
    bit = torch.arange(8, device="npu", dtype=torch.int32)
    initial = torch.bitwise_and(torch.bitwise_right_shift(0xA5, bit), 1).bool()
    expected_bits = initial.expand(m, n // 8, 8).clone().reshape(m, n)
    expected_bits[:, :k] = (a.float() @ b.float())[:, :k] > 0
    expected = (expected_bits.reshape(m, n // 8, 8).to(torch.int32) * (1 << bit)).sum(-1).to(torch.uint8)
    _packed_mask_store_cv[(triton.cdiv(m, 128), triton.cdiv(n, block_n))](
        a, b, packed, m, n, k, 128, block_n, num_warps=4, compile_mode="simd",
        enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_store_shared_byte(Packed):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    cols = tl.arange(0, 64)
    bit = tl.program_id(0)
    keep = (cols & 1) == 0
    # Eight programs own disjoint logical bits in one physical GM byte.
    valid = (cols >= bit) & (cols < bit + 1)
    tl.store(bits + cols, keep, mask=valid)


def test_packed_mask_store_hint_shared_byte():
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    packed = torch.full((33,), 0xAA, device="npu", dtype=torch.uint8)
    expected = torch.full_like(packed, 0xAA)
    expected[0] = 0x55
    for _ in range(10):
        packed.fill_(0xAA)
        _packed_mask_store_shared_byte[(8,)](
            packed, num_warps=4, compile_mode="simd", enable_dynamic_cv_pipeline=True)
        torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_store_nd(Packed, K, ROW_BYTES: tl.constexpr,
                          HEAD_STRIDE: tl.constexpr, BLOCK_N: tl.constexpr,
                          RANK: tl.constexpr):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    cols = tl.arange(0, BLOCK_N)
    if RANK == 1:
        offsets = cols
        linear = cols
        valid = cols < K
    else:
        heads = tl.arange(0, 2)[:, None, None]
        rows = tl.arange(0, 4)[None, :, None]
        cols = cols[None, None, :]
        offsets = heads * (HEAD_STRIDE * 8) + rows * (ROW_BYTES * 8) + cols
        linear = (heads * 4 + rows) * BLOCK_N + cols
        valid = (rows < 3) & (cols < K)
    result = (linear & 3) < 2
    tl.store(bits + offsets, result, mask=valid)


@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("block_n", [128, 512])
def test_packed_mask_store_hint_nd(rank, block_n):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    k = block_n - 13
    row_bytes = triton.cdiv(k, 8) + 3
    head_stride = 5 * row_bytes
    storage_bytes = row_bytes if rank == 1 else 2 * head_stride
    packed = torch.full((storage_bytes + 33,), 0xAA, device="npu", dtype=torch.uint8)
    expected = packed.clone()
    prefix = () if rank == 1 else (2, 3)
    bit = torch.arange(8, device="npu", dtype=torch.int32)
    initial = torch.bitwise_and(torch.bitwise_right_shift(0xAA, bit), 1).bool()
    dense = initial.expand(prefix + (row_bytes, 8)).clone().reshape(prefix + (row_bytes * 8,))
    cols = torch.arange(k, device="npu", dtype=torch.int32)
    dense[..., :k] = (cols & 3) < 2
    groups = dense.reshape(prefix + (row_bytes, 8)).to(torch.int32)
    payload = (groups * (1 << bit)).sum(-1).to(torch.uint8)
    if rank == 1:
        expected[:row_bytes] = payload
    else:
        for head in range(2):
            expected[head * head_stride:head * head_stride + 3 * row_bytes] = payload[head].reshape(-1)
    _packed_mask_store_nd[(1,)](
        packed, k, row_bytes, head_stride, block_n, rank, num_warps=4,
        compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_roundtrip(Input, Output, Q: tl.constexpr, K,
                           ROW_BYTES: tl.constexpr, BLOCK_N: tl.constexpr):
    input_bits = Input.to(tl.pointer_type(tl.int1))
    output_bits = Output.to(tl.pointer_type(tl.int1))
    al.compile_hint(input_bits, "packed_bool")
    al.compile_hint(output_bits, "packed_bool")
    rows = tl.arange(0, 32)[:, None]
    cols = tl.arange(0, BLOCK_N)[None, :]
    offsets = rows * (ROW_BYTES * 8) + cols
    valid = (rows < Q) & (cols < K)
    keep = tl.load(input_bits + offsets, mask=valid, other=False)
    tl.store(output_bits + offsets, keep, mask=valid)


@pytest.mark.parametrize("block_n", [64, 128, 256, 512])
def test_packed_mask_load_store_roundtrip(block_n):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    q, k = 3, block_n - 13
    row_bytes = triton.cdiv(k, 8)
    source = torch.randint(0, 256, (q, row_bytes), device="npu", dtype=torch.int32).to(torch.uint8)
    output = torch.full((q * row_bytes + 33,), 0xA5, device="npu", dtype=torch.uint8)
    expected = output.clone()
    payload = source.clone()
    mask = (1 << (k % 8)) - 1
    payload[:, -1] = (source[:, -1] & mask) | (0xA5 & (255 ^ mask))
    expected[:q * row_bytes] = payload.reshape(-1)
    _packed_mask_roundtrip[(1,)](
        source, output, q, k, row_bytes, block_n, num_warps=4,
        compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_store_equality(Packed, Index):
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    cols = tl.arange(0, 64)
    keep = (cols & 1) == 0
    tl.store(bits + cols, keep, mask=cols == Index)


@pytest.mark.parametrize("index", [-1, 0, 7, 8, 63, 64, 65])
def test_packed_mask_store_hint_equality_bounds(index):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    packed = torch.full((33,), 0xAA, device="npu", dtype=torch.uint8)
    expected = packed.clone()
    if 0 <= index < 64:
        mask = 1 << (index % 8)
        value = (0xAA & (255 ^ mask)) | (mask if index % 2 == 0 else 0)
        expected[index // 8] = value
    _packed_mask_store_equality[(1,)](
        packed, index, num_warps=4, compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_store_interval(Packed, Begin, End):
    bits = (Packed + 5).to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    rows = tl.arange(0, 4)[:, None]
    cols = tl.arange(0, 64)[None, :]
    result = ((rows + cols) & 1) == 0
    valid = (rows < 3) & (cols >= Begin) & (cols < End)
    tl.store(bits + rows * 88 + cols, result, mask=valid)


@pytest.mark.parametrize("begin,end", [(3, 13), (7, 9), (7, 17), (5, 45), (8, 24), (9, 15),
                                         (-5, 3), (61, 80), (40, 24)])
def test_packed_mask_store_hint_interval(begin, end):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    packed = torch.full((5 + 3 * 11 + 33,), 0x5A, device="npu", dtype=torch.uint8)
    expected = packed.clone()
    bit = torch.arange(8, device="npu", dtype=torch.int32)
    initial = torch.bitwise_and(torch.bitwise_right_shift(0x5A, bit), 1).bool()
    dense = initial.expand(3, 11, 8).clone().reshape(3, 88)
    rows = torch.arange(3, device="npu", dtype=torch.int32)[:, None]
    cols = torch.arange(64, device="npu", dtype=torch.int32)[None, :]
    valid = (cols >= begin) & (cols < end)
    dense[:, :64] = torch.where(valid, ((rows + cols) & 1) == 0, dense[:, :64])
    groups = dense.reshape(3, 11, 8).to(torch.int32)
    payload = (groups * (1 << bit)).sum(-1).to(torch.uint8)
    expected[5:5 + 3 * 11] = payload.reshape(-1)
    _packed_mask_store_interval[(1,)](
        packed, begin, end, num_warps=4, compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("block_n", [128, 256])
@pytest.mark.parametrize("tail", [False, True])
def test_packed_mask_store_hint_f16_predicate(block_n, tail):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    q = 7
    k = block_n - 13 if tail else block_n
    row_bytes = triton.cdiv(k, 8) + 3
    values = torch.randint(-3, 4, (q, block_n), device="npu", dtype=torch.int32).to(torch.float16)
    packed = torch.full((q * row_bytes + 33,), 0xA5, device="npu", dtype=torch.uint8)
    expected = packed.clone()
    bit = torch.arange(8, device="npu", dtype=torch.int32)
    initial = torch.bitwise_and(torch.bitwise_right_shift(0xA5, bit), 1).bool()
    dense = initial.expand(q, row_bytes, 8).clone().reshape(q, row_bytes * 8)
    dense[:, :k] = values[:, :k] > 0
    groups = dense.reshape(q, row_bytes, 8).to(torch.int32)
    payload = (groups * (1 << bit)).sum(-1).to(torch.uint8)
    expected[:q * row_bytes] = payload.reshape(-1)
    # An f16 comparison produces a different predicate layout from i32/f32.
    _packed_mask_store[(1,)](
        values, packed, q, k, row_bytes, 32, block_n, False, False, 0,
        num_warps=4, compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@triton.jit
def _packed_mask_store_cv_runtime(A, B, Packed, M, K, N: tl.constexpr,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                  COLUMN_REDUCTION: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, 32)
    a = tl.load(A + rows[:, None] * 32 + reduction[None, :],
                mask=rows[:, None] < M, other=0)
    b = tl.load(B + reduction[:, None] * N + cols[None, :],
                mask=cols[None, :] < N, other=0)
    score = tl.dot(a, b)
    if COLUMN_REDUCTION:
        # A reduction along rows constrains the producer's partition axis.
        threshold = tl.max(score, axis=0)[None, :] - 1.0
        keep = score > threshold
    else:
        keep = score > 0
    bits = Packed.to(tl.pointer_type(tl.int1))
    al.compile_hint(bits, "packed_bool")
    ptrs = bits + rows[:, None] * N + cols[None, :]
    tl.store(ptrs, keep, mask=(rows[:, None] < M) & (cols[None, :] < K))


@pytest.mark.parametrize("block_n", [128, 256])
@pytest.mark.parametrize("rows", [191, 256])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("column_reduction", [False, True])
def test_packed_mask_store_hint_cv_runtime(block_n, rows, tail, column_reduction):
    properties = torch.npu.get_device_properties(0)
    if "950" not in properties.name and "910_95" not in properties.name:
        pytest.skip("packed bool storage currently targets Ascend950")
    k = block_n - 13 if tail else block_n
    a = torch.randint(-2, 3, (rows, 32), device="npu", dtype=torch.int32).to(torch.float16)
    b = torch.randint(-2, 3, (32, block_n), device="npu", dtype=torch.int32).to(torch.float16)
    packed = torch.full((rows + 3, block_n // 8), 0xA5,
                        device="npu", dtype=torch.uint8)
    bit = torch.arange(8, device="npu", dtype=torch.int32)
    initial = torch.bitwise_and(torch.bitwise_right_shift(0xA5, bit), 1).bool()
    expected_bits = initial.expand(rows + 3, block_n // 8, 8).clone().reshape(rows + 3, block_n)
    score = a.float() @ b.float()
    if column_reduction:
        padded_rows = triton.cdiv(rows, 128) * 128
        padded_score = torch.zeros((padded_rows, block_n), device="npu", dtype=torch.float32)
        padded_score[:rows] = score
        tiles = padded_score.reshape(-1, 128, block_n)
        threshold = tiles.amax(dim=1, keepdim=True) - 1.0
        keep = (tiles > threshold).reshape(padded_rows, block_n)[:rows]
    else:
        keep = score > 0
    expected_bits[:rows, :k] = keep[:, :k]
    expected = (expected_bits.reshape(rows + 3, block_n // 8, 8).to(torch.int32)
                * (1 << bit)).sum(-1).to(torch.uint8)
    _packed_mask_store_cv_runtime[(triton.cdiv(rows, 128),)](
        a, b, packed, rows, k, block_n, 128, block_n, column_reduction,
        num_warps=4, compile_mode="simd", enable_dynamic_cv_pipeline=True)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)
