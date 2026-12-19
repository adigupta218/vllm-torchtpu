# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""On-TPU tests for the fused all-reduce + residual add + RMSNorm + FP8 linear
(kernels/collectives/all_reduce_fp8_stream.py) against the unfused ops: the
small all-reduce, the residual add and RMSNorm of ir_ops.fused_add_rms_norm,
then fp8_stream's matmul or gated MLP."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import all_reduce_fp8_stream as arf
from vllm_torchtpu.kernels.collectives import small_all_reduce as sar
from vllm_torchtpu.kernels.quantized_matmul import fp8_stream

P = jax.sharding.PartitionSpec
EPS = 1e-5


@pytest.fixture(autouse=True)
def _runtime_checks(monkeypatch):
    # The served kernel skips Mosaic's semaphore and bounds checks: run every
    # test with them, so an unbalanced semaphore halts instead of passing.
    monkeypatch.setattr(arf, "_CHECKS", True)
    arf._build.cache_clear()
    yield
    arf._build.cache_clear()


def _needs_tpus():
    # Called inside tests: touching the backend during collection claims the
    # TPU (tests/conftest.py).
    if jax.default_backend() != "tpu" or jax.device_count() < 2:
        pytest.skip("needs at least 2 TPU devices")


def _mesh():
    devices = sorted(jax.devices(), key=lambda d: d.id)
    return jax.sharding.Mesh(np.asarray(devices), ("d",))


def _reference(x, residual, norm_w, rank, w1, s1, w2=None, s2=None, *, n):
    total = sar.all_reduce(x, rank, axis_name="d", n=n, max_bytes=1 << 30)
    r = (total.astype(jnp.float32) + residual.astype(jnp.float32)).astype(jnp.bfloat16)
    y = r.astype(jnp.float32)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=1, keepdims=True) + EPS)
    y = (y * norm_w.astype(jnp.float32)).astype(jnp.bfloat16)
    if w2 is None:
        return fp8_stream.fp8_stream_matmul(y, w1, s1), r
    return fp8_stream.fp8_stream_gated_mlp(y, w1, s1, w2, s2), r


def _operands(mesh, m, h, n1, n2, seed):
    """Per-rank partials, a replicated residual and norm weight, and per-rank
    FP8 weights, stacked on axis 0 for the mesh axis."""
    n = mesh.devices.size
    rng = np.random.default_rng(seed)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    args = [
        put(rng.standard_normal((n * m, h)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        put(rng.uniform(0.5, 1.5, n * n1) * 1e-3, jnp.float32),
    ]
    if n2 is not None:
        args += [
            fp8(n1 // 2, n2),
            put(rng.uniform(0.5, 1.5, n * n2) * 1e-3, jnp.float32),
        ]
    return args


def _run(mesh, body, args):
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("d"),) * len(args),
            out_specs=(P("d"), P("d")),
            check_vma=False,
        )
    )
    return [np.asarray(a.astype(jnp.float32)) for a in fn(*args)]


def _oracle(args, residual, *, n, m, h, n1, n2):
    """Rank 0's linear in float64 from the bf16 residual, without FP8
    activation quantization."""
    a = [np.asarray(x.astype(jnp.float32), np.float64) for x in args]
    r = residual.reshape(n, m, h)[0].astype(np.float64)
    y = r / np.sqrt((r * r).mean(1, keepdims=True) + EPS) * a[2].reshape(n, h)[0]
    out = (y @ a[4].reshape(n, h, n1)[0]) * a[5].reshape(n, n1)[0]
    if n2 is None:
        return out
    gate, up = out[:, : n1 // 2], out[:, n1 // 2 :]
    act = gate / (1.0 + np.exp(-gate)) * up
    return (act @ a[6].reshape(n, n1 // 2, n2)[0]) * a[7].reshape(n, n2)[0]


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize(
    "m,h_per_rank,n1,gated",
    [
        (16, 1536, 1792, False),  # Mistral-Medium-3.5 TP8 qkv_proj
        (16, 1536, 7168, True),  # and its MLP
        (32, 1536, 7168, True),
        (8, 256, 512, False),  # padded to a whole bf16 row tile
        (16, 256, 1024, True),
    ],
)
def test_matches_unfused_ops(m, h_per_rank, n1, gated):
    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    h = n * h_per_rank
    n2 = h if gated else None
    args = _operands(mesh, m, h, n1, n2, seed=m + n1)
    outs = [
        _run(
            mesh,
            functools.partial(
                arf.all_reduce_norm_linear, n=n, eps=EPS, max_prefix=max_prefix
            ),
            args,
        )
        for max_prefix in (None, 0, 6)
    ]
    want_out, want_res = _run(mesh, functools.partial(_reference, n=n), args)
    out, res = outs[0]
    # The residual add and the all-reduce are the unfused ops' arithmetic.
    np.testing.assert_array_equal(res, want_res)
    for d in range(1, n):
        np.testing.assert_array_equal(res.reshape(n, m, h)[d], res.reshape(n, m, h)[0])
    # How many weight tiles are copied ahead does not change the arithmetic.
    for other, _ in outs[1:]:
        np.testing.assert_array_equal(other, out)
    # RMSNorm reduces in another order than XLA's, which moves some bf16
    # roundings of the normed rows and so their FP8 quantization (twice for a
    # gated MLP): the kernel must be as close to float64 as the unfused ops.
    oracle = _oracle(args, want_res, n=n, m=m, h=h, n1=n1, n2=n2)
    scale = np.abs(oracle).max()
    err = np.abs(out.reshape(n, m, -1)[0] - oracle).max() / scale
    want_err = np.abs(want_out.reshape(n, m, -1)[0] - oracle).max() / scale
    assert err <= 1.25 * want_err + 1e-3, (err, want_err)


@pytest.mark.cpu_test
def test_plan_holds_a_matmul_weight_and_an_mlp_prefix():
    rows1, tiles1, _, tiles2, prefix, vmem = arf._plan(32, 12288, 1792, None)
    assert (rows1, tiles1, tiles2, prefix) == (1024, 12, 0, 12)
    assert vmem <= arf._max_vmem_bytes(32)
    rows1, tiles1, rows2, tiles2, prefix, vmem = arf._plan(32, 12288, 7168, 12288)
    assert (rows1, tiles1, rows2, tiles2) == (256, 48, 128, 28)
    assert 0 < prefix <= tiles1 - fp8_stream._NBUF
    assert vmem <= arf._max_vmem_bytes(32)
    assert arf._plan(32, 12288, 7168, 12288, max_prefix=0)[4] == 0


@pytest.mark.cpu_test
@pytest.mark.parametrize("m", [16, 32])
def test_plan_fills_the_vmem_limit_with_the_built_scratch(m):
    # A Mistral 3 decode layer's MLP call with o_proj in front, over 8 ranks.
    n, h, n1, n2, kx = 8, 12288, 7168, 12288, 1536
    rows1, tiles1, _, _, prefix, vmem = arf._plan(m, h, n1, n2, kx=kx, n=n)
    # _plan counts the norm weight as f32, whatever the caller passes.
    scratch = arf._scratch(n, m, h, n1, n2, kx, prefix, jnp.float32)
    assert vmem == arf._vmem_bytes(scratch) + arf._vmem_headroom(m, h)
    assert vmem <= arf._max_vmem_bytes(m)
    assert arf._max_vmem_bytes(m) - vmem < rows1 * n1  # no further tile fits
    assert fp8_stream._NBUF <= prefix <= tiles1 - fp8_stream._NBUF


@pytest.mark.cpu_test
@pytest.mark.parametrize("m", [16, 32])
def test_plan_tail_w3_chunk_layout(m):
    # Mistral 3.5 decode layer's full fused call (front o_proj + MLP + tail qkv + RoPE).
    n, h, n1, n2, kx, n3 = 8, 12288, 7168, 12288, 1536, 1792
    rows1, tiles1, _, tiles2, prefix, vmem = arf._plan(
        m, h, n1, n2, kx=kx, n=n, out_parts=True, n3=n3, rope=True
    )
    assert vmem <= arf._max_vmem_bytes(m)
    assert fp8_stream._NBUF <= prefix <= tiles1 - fp8_stream._NBUF
    assert arf._tail_sub_w(h // n) == 512
    assert arf._tail_sub_w(h // n, m) == (h // n if m <= 16 else 512)
    assert arf._tail_sub_w(640, m) == 128
    assert arf._tail_sub_w(384, m) == 384
    assert arf._tail_sub_w(2048, m) == (1024 if m <= 16 else 512)
    _, phase1 = arf._scoped(n, m, h, n1, n3, prefix)
    assert phase1[0].shape == (n, h // n, n3)
    if m <= 16:
        assert len(phase1) == 1
    else:
        assert len(phase1) == 2
        assert phase1[1].shape == (m, n3)


@pytest.mark.cpu_test
def test_plan_res_vmem_aliasing():
    n, h, n1, n2, kx, n3 = 8, 12288, 7168, 12288, 1536, 1792
    assert arf._res_in_vmem(16, kx)
    assert not arf._res_in_vmem(32, kx)
    assert not arf._res_in_vmem(16, None)
    # Full fused decode call (m=16, kx=1536) omits res_v from scratch while
    # preserving prefix=18 and leaving >= 384 KiB below the 48 MiB budget for
    # XLA's VMEM coloring of the aliased residual.
    _, _, _, _, prefix, vmem = arf._plan(
        16, h, n1, n2, kx=kx, n=n, out_parts=True, n3=n3, rope=True
    )
    assert prefix == 18
    assert arf._max_vmem_bytes(16) - vmem >= 16 * h * 2
    s16 = arf._scratch(n, 16, h, n1, n2, kx, prefix, jnp.bfloat16, True, n3, True)
    s32 = arf._scratch(n, 32, h, n1, n2, kx, prefix, jnp.bfloat16, True, n3, True)
    # m=16 omits res_v (1), down hs_v (1), and front xq_v/xs_v (2) vs m=32.
    assert len(s32) == len(s16) + 4


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "out_parts,n3,rope,want_prefix",
    [
        (True, 1792, True, 18),  # Mistral-3.5 layers 0..86
        (False, None, False, 18),  # Mistral-3.5 layer 87
    ],
)
def test_plan_w8a16_front_and_down_scratch(out_parts, n3, rope, want_prefix):
    n, h, n1, n2, kx = 8, 12288, 7168, 12288, 1536
    inter = n1 // 2
    assert arf._w8a16_front(16) and not arf._w8a16_front(32)
    assert arf._w8a16_down(16) and not arf._w8a16_down(32)
    _, _, _, _, prefix16, vmem16 = arf._plan(
        16, h, n1, n2, kx=kx, n=n, out_parts=out_parts, n3=n3, rope=rope
    )
    assert prefix16 == want_prefix
    assert vmem16 <= arf._max_vmem_bytes(16)
    assert arf._max_vmem_bytes(16) - vmem16 >= 16 * h * 2
    # At m=16, bf16 (16, inter) uses the exact same tile-padded VMEM as fp8.
    assert arf._vmem_bytes([arf.pltpu.VMEM((16, inter), jnp.bfloat16)]) == (
        arf._vmem_bytes([arf.pltpu.VMEM((16, inter), fp8_stream.FP8)])
    )
    s16 = arf._scratch(
        n, 16, h, n1, n2, kx, prefix16, jnp.bfloat16, out_parts, n3, rope
    )
    s32 = arf._scratch(
        n, 32, h, n1, n2, kx, prefix16, jnp.bfloat16, out_parts, n3, rope
    )
    assert len(s32) == len(s16) + 4
    vmem16_refs = [r for r in s16 if r.memory_space == arf.pltpu.MemorySpace.VMEM]
    vmem32_refs = [r for r in s32 if r.memory_space == arf.pltpu.MemorySpace.VMEM]
    assert any(r.shape == (16, inter) and r.dtype == jnp.bfloat16 for r in vmem16_refs)
    assert not any(r.shape == (16, kx) and r.dtype == fp8_stream.FP8 for r in vmem16_refs)
    assert any(r.shape == (32, inter) and r.dtype == fp8_stream.FP8 for r in vmem32_refs)
    assert any(r.shape == (32, kx) and r.dtype == fp8_stream.FP8 for r in vmem32_refs)
    # Whole-piece W8A16 contractions in _front and down_parts use lane-aligned
    # loaded pieces while keeping acc_x / acc2 in VMEM.
    front_piece = kx // arf._FRONT_PIECES
    rows_x = fp8_stream._tile_rows(kx, h)
    assert front_piece == 768 and front_piece % rows_x == 0 and front_piece > rows_x
    if out_parts:
        rows2 = fp8_stream._tile_rows(inter, n2)
        piece2 = arf._part_rows(inter, h // n, rows2)
        assert piece2 == 896 and piece2 % rows2 == 0 and piece2 > rows2


@pytest.mark.cpu_test
@pytest.mark.parametrize("m", [16, 32])
def test_plan_coalesced_scales_and_rope_omits_ov(m):
    n, h, n1, n2, kx, n3 = 8, 12288, 7168, 12288, 1536, 1792
    assert arf._vmem_bytes([arf.pltpu.VMEM((h,), jnp.float32)]) == h * 4
    s_rope = arf._scratch(n, m, h, n1, n2, kx, 18, jnp.bfloat16, True, n3, True)
    s_norope = arf._scratch(n, m, h, n1, n2, kx, 18, jnp.bfloat16, True, n3, False)
    vmem_rope = [r for r in s_rope if r.memory_space == arf.pltpu.MemorySpace.VMEM]
    vmem_norope = [r for r in s_norope if r.memory_space == arf.pltpu.MemorySpace.VMEM]
    # Coalesced flat (h,) F32 buffers for s2_v and sx_v; no (n, w) scale buffers.
    assert sum(1 for r in vmem_rope if r.shape == (h,) and r.dtype == jnp.float32) == 2
    assert not any(r.shape == (n, h // n) and r.dtype == jnp.float32 for r in vmem_rope)
    # rope=True omits dead o_v ((m, n3) bf16).
    assert not any(r.shape == (m, n3) and r.dtype == jnp.bfloat16 for r in vmem_rope)
    assert any(r.shape == (m, n3) and r.dtype == jnp.bfloat16 for r in vmem_norope)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("m", [16, 32])
def test_mlp_output_in_parts_matches_the_whole_output(m):
    # A gated MLP call (o_proj in front) whose output goes out as the next
    # all-reduce's first round, then the qkv call that finishes it: the same
    # bits as the gated MLP's whole output all-reduced by the qkv call.
    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    h, n1, kx, nqkv = n * 256, 1024, 512, 512
    rng = np.random.default_rng(m)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    def scale(cols):
        return put(rng.uniform(0.5, 1.5, n * cols) * 1e-3, jnp.float32)

    def norm_w():
        return put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16)

    args = [
        put(rng.standard_normal((n * m, kx)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        norm_w(),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        scale(n1),
        fp8(n1 // 2, h),
        scale(h),
        fp8(kx, h),
        scale(h),
        norm_w(),
        fp8(h, nqkv),
        scale(nqkv),
    ]

    def chain(parts, chips=None):
        def body(x, res, nw2, rank, w1, s1, w2, s2, wx, sx, nw1, wq, sq):
            fused = functools.partial(
                arf.all_reduce_norm_linear, n=n, eps=EPS, chips=chips
            )
            out, res = fused(
                x, res, nw2, rank, w1, s1, w2, s2, wx, sx, out_parts=parts
            )
            return fused(out, res, nw1, rank, wq, sq, x_parts=parts)

        return body

    want_out, want_res = _run(mesh, chain(False), args)
    out, res = _run(mesh, chain(True), args)
    np.testing.assert_array_equal(res, want_res)
    np.testing.assert_array_equal(out, want_out)
    # Gathered by chip (two TensorCores per chip on tpu7x), and with the
    # second all-reduce and the qkv linear in the MLP call (`tail`): the
    # same bits.
    chips = sar.device_chip_coords(list(mesh.devices.flat))
    if chips is None or sar.chip_routes(chips) is None:
        pytest.skip("needs two devices per chip")
    out, res = _run(mesh, chain(True, chips), args)
    np.testing.assert_array_equal(res, want_res)
    np.testing.assert_array_equal(out, want_out)

    def tail_call(x, res, nw2, rank, w1, s1, w2, s2, wx, sx, nw1, wq, sq):
        return arf.all_reduce_norm_linear(
            x,
            res,
            nw2,
            rank,
            w1,
            s1,
            w2,
            s2,
            wx,
            sx,
            n=n,
            eps=EPS,
            out_parts=True,
            tail=(nw1, wq, sq),
            chips=chips,
        )

    out, res = _run(mesh, tail_call, args)
    # The residual is bit-identical to the unfused two-call chain.
    np.testing.assert_array_equal(res, want_res)
    # The overlapped tail runs W8A16 (bf16 x fp8) without FP8 activation
    # quantization, so its output must be at least as close to float64 as the
    # W8A8 reference across every rank.
    oracle = _oracle(
        [args[0], args[1], args[10], args[3], args[11], args[12]],
        want_res,
        n=n,
        m=m,
        h=h,
        n1=nqkv,
        n2=None,
    )
    scale = np.abs(oracle).max()
    err = np.abs(out.reshape(n, m, nqkv)[0] - oracle).max() / scale
    want_err = np.abs(want_out.reshape(n, m, nqkv)[0] - oracle).max() / scale
    assert err <= want_err + 1e-3, (err, want_err)


def _rotate(x, cos, sin):
    """`rope_in_graph._rotate_neox_full_fp32` on x [tokens, heads, 128]."""
    d = x.shape[-1]
    xf = x.astype(jnp.float32)
    cos2 = jnp.concatenate([cos, cos], -1).astype(jnp.float32)[:, None, :]
    sin2 = jnp.concatenate([-sin, sin], -1).astype(jnp.float32)[:, None, :]
    swapped = jnp.concatenate([xf[..., d // 2 :], xf[..., : d // 2]], -1)
    return (xf * cos2 + swapped * sin2).astype(x.dtype)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("m,num_q_heads", [(16, 12), (32, 12), (16, 4)])
def test_tail_rotates_qkv_into_attention_inputs(m, num_q_heads):
    # The tail qkv projection rotated in the call (given cos_sin): the bits
    # of the plain tail call's output rotated by XLA and packed by RPA v3's
    # prepare_inputs, and the same residual.
    from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa

    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    d = 128
    h, n1, nqkv = n * 256, 1024, (num_q_heads + 2) * d
    rng = np.random.default_rng(m + num_q_heads)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    def scale(cols):
        return put(rng.uniform(0.5, 1.5, n * cols) * 1e-3, jnp.float32)

    def norm_w():
        return put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16)

    angles = rng.integers(0, 8192, (m, 1)) / (1e4 ** (np.arange(d // 2) / (d // 2)))
    cos_sin = 1.4 * np.concatenate([np.cos(angles), np.sin(angles)], -1)
    args = [
        put(rng.standard_normal((n * m, h)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        norm_w(),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        scale(n1),
        fp8(n1 // 2, h),
        scale(h),
        norm_w(),
        fp8(h, nqkv),
        scale(nqkv),
        put(np.tile(cos_sin, (n, 1)), jnp.bfloat16),
    ]
    chips = sar.device_chip_coords(list(mesh.devices.flat))

    def call(rope):
        def body(x, res, nw2, rank, w1, s1, w2, s2, nw1, wq, sq, cs):
            return arf.all_reduce_norm_linear(
                x,
                res,
                nw2,
                rank,
                w1,
                s1,
                w2,
                s2,
                n=n,
                eps=EPS,
                out_parts=True,
                tail=(nw1, wq, sq),
                chips=chips,
                cos_sin=cs if rope else None,
            )

        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("d"),) * len(args),
                out_specs=(P("d"),) * (3 if rope else 2),
                check_vma=False,
            )
        )

    out, want_res = call(False)(*args)
    q, kv, res = call(True)(*args)
    np.testing.assert_array_equal(np.asarray(res), np.asarray(want_res))
    cs = jnp.asarray(cos_sin, jnp.bfloat16)
    cos, sin = cs[:, : d // 2], cs[:, d // 2 :]
    for r in range(n):
        o = out[r * m : (r + 1) * m]
        want_q, want_kv = rpa.prepare_inputs(
            _rotate(o[:, : num_q_heads * d].reshape(m, num_q_heads, d), cos, sin),
            _rotate(o[:, num_q_heads * d : -d].reshape(m, 1, d), cos, sin),
            o[:, -d:].reshape(m, 1, d),
            fuse_non_tiling_axis_swap=False,
        )
        for got, want in ((q[r : r + 1], want_q), (kv[r * m : (r + 1) * m], want_kv)):
            assert got.shape == want.shape
            got_f32 = np.asarray(got.astype(jnp.float32))
            want_f32 = np.asarray(want.astype(jnp.float32))
            # Fused RoPE consumes f32 acc3 * inv_rms * s3 directly without the
            # o_v bf16 round-trip, so rotated heads can differ by ~1 bf16 ULP.
            scale = max(float(np.abs(want_f32).max()), 1e-6)
            np.testing.assert_allclose(got_f32, want_f32, rtol=2e-2, atol=2e-2 * scale)
        # Unrotated v values have identical f32->bf16 rounding and stay bit-exact.
        got_v = kv[r * m : (r + 1) * m, :, 1, :]
        want_v = want_kv[:, :, 1, :]
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got_v, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(want_v, jnp.uint16)),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("m,want_prefix", [(16, 18), (32, 22)])
def test_plan_final_norm_preserves_prefix_and_vmem(m, want_prefix):
    # Mistral-3.5 Layer 87 (whole-width down_proj + front o_proj + final_norm):
    # reusing nw_v and io_sem[1] keeps the exact same prefix and VMEM budget.
    n, h, n1, n2, kx = 8, 12288, 7168, 12288, 1536
    base = arf._plan(m, h, n1, n2, kx=kx, n=n)
    fused = arf._plan(m, h, n1, n2, kx=kx, n=n, final_norm=True)
    assert fused == base
    assert fused[4] == want_prefix
    assert fused[5] <= arf._max_vmem_bytes(m)
    if m <= 16:
        assert arf._max_vmem_bytes(m) - fused[5] >= m * h * 2
    assert arf.supports(n, m, h, n1, n2, kx=kx, final_norm=True)
    assert not arf.supports(n, m, h, n1, n2, kx=kx, out_parts=True, final_norm=True)
    assert not arf.supports(
        n, m, h, n1, n2, kx=kx, out_parts=True, n3=1792, final_norm=True
    )
    assert not arf.supports(n, m, h, n1, n2 - 128, kx=kx, final_norm=True)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("m", [16, 32])
@pytest.mark.parametrize("with_front", [False, True])
def test_final_norm_matches_unfused_all_reduce_and_rms_norm(m, with_front):
    # Layer 87 fused post-stream VMEM all-reduce + final RMSNorm must match the
    # unfused whole-width call followed by small_all_reduce + fused_add_rms_norm.
    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    h, n1, kx = n * 256, 1024, 512
    rng = np.random.default_rng(m * 10 + int(with_front))
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    def scale(cols):
        return put(rng.uniform(0.5, 1.5, n * cols) * 1e-3, jnp.float32)

    def norm_w():
        return put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16)

    x_cols = kx if with_front else h
    args = [
        put(rng.standard_normal((n * m, x_cols)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        norm_w(),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        scale(n1),
        fp8(n1 // 2, h),
        scale(h),
        norm_w(),
    ]
    if with_front:
        args += [fp8(kx, h), scale(h)]
    chips = sar.device_chip_coords(list(mesh.devices.flat))

    def unfused_body(*a):
        x, res, nw, rank, w1, s1, w2, s2, final_nw = a[:9]
        wx, sx = a[9:11] if with_front else (None, None)
        out, mid_res = arf.all_reduce_norm_linear(
            x, res, nw, rank, w1, s1, w2, s2, wx, sx, n=n, eps=EPS, chips=chips
        )
        total = sar.all_reduce(out, rank, axis_name="d", n=n, max_bytes=1 << 30)
        r = (total.astype(jnp.float32) + mid_res.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        y = r.astype(jnp.float32)
        y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=1, keepdims=True) + EPS)
        normed = (y * final_nw.astype(jnp.float32)).astype(jnp.bfloat16)
        return normed, r

    def fused_body(*a):
        x, res, nw, rank, w1, s1, w2, s2, final_nw = a[:9]
        wx, sx = a[9:11] if with_front else (None, None)
        return arf.all_reduce_norm_linear(
            x,
            res,
            nw,
            rank,
            w1,
            s1,
            w2,
            s2,
            wx,
            sx,
            n=n,
            eps=EPS,
            chips=chips,
            final_norm_w=final_nw,
        )

    want_out, want_res = _run(mesh, unfused_body, args)
    out, res = _run(mesh, fused_body, args)
    np.testing.assert_array_equal(res, want_res)
    for d in range(1, n):
        np.testing.assert_array_equal(
            res.reshape(n, m, h)[d], res.reshape(n, m, h)[0]
        )
        np.testing.assert_array_equal(
            out.reshape(n, m, h)[d], out.reshape(n, m, h)[0]
        )
    scale_val = max(float(np.abs(want_out).max()), 1e-6)
    np.testing.assert_allclose(out, want_out, rtol=2e-2, atol=2e-2 * scale_val)


@pytest.mark.cpu_test
@pytest.mark.parametrize("m", [16, 32])
def test_supports_gate_up_interleave_block(m):
    n, h, n1, n2, kx, n3 = 8, 12288, 7168, 12288, 1536, 1792
    assert arf.supports(
        n, m, h, n1, n2, kx=kx, out_parts=True, n3=n3, rope=True, gate_up_interleave_block=256
    )
    assert arf.supports(
        n, m, h, n1, n2, kx=kx, final_norm=True, gate_up_interleave_block=256
    )
    assert not arf.supports(
        n, m, h, 1792, None, gate_up_interleave_block=256
    )
    assert not arf.supports(
        n, m, h, n1, n2, gate_up_interleave_block=192
    )


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("m", [16, 32])
def test_interleaved_gate_up_matches_uninterleaved(m):
    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    h, n1, n2 = n * 256, 1024, n * 256
    ib = 256
    args = _operands(mesh, m, h, n1, n2, seed=m + 77)
    want_out, want_res = _run(
        mesh, functools.partial(arf.all_reduce_norm_linear, n=n, eps=EPS), args
    )
    w1_np = np.asarray(args[4].astype(jnp.float32)).reshape(n, h, 2, n1 // (2 * ib), ib)
    w1_inter = w1_np.transpose(0, 1, 3, 2, 4).reshape(n * h, n1)
    s1_np = np.asarray(args[5]).reshape(n, 2, n1 // (2 * ib), ib)
    s1_inter = s1_np.transpose(0, 2, 1, 3).reshape(n * n1)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    inter_args = list(args)
    inter_args[4] = jax.device_put(jnp.asarray(w1_inter, jnp.float8_e4m3fn), sharding)
    inter_args[5] = jax.device_put(jnp.asarray(s1_inter, jnp.float32), sharding)
    got_out, got_res = _run(
        mesh,
        functools.partial(
            arf.all_reduce_norm_linear, n=n, eps=EPS, gate_up_interleave_block=ib
        ),
        inter_args,
    )
    np.testing.assert_array_equal(got_res, want_res)
    np.testing.assert_array_equal(got_out, want_out)
