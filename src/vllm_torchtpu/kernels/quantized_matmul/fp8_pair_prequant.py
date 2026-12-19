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
"""Per-channel FP8 matmul on pre-quantized activations that arrive as bfloat16
byte pairs (Pallas).

Computes ``xla_prequantized_matmul(unpack(x_p), x_scale, w_q, w_scale)``
(``util.py``), i.e. ``bf16((f32(x_q @ w_q) * x_scale) * w_scale)``, where
``x_p`` [m, k // 2] holds the FP8 bytes of ``x_q`` [m, k] as
``fp8_linear_op._pack_fp8_pairs`` packs them (byte j low, byte j + k // 2
high, plus ``PAIR_OFFSET``). The pairs are unpacked into a VMEM copy of
``x_q``, so the unpacked bytes never round-trip through HBM as they do between
XLA's unpack fusion and its matmul. Every grid step contracts the whole K in
one dot, as XLA's matmul fusion does.

Column blocks are the outer grid axis, so each weight byte is read from HBM
once. When the whole weight fits in VMEM it is the only column block and the
rows stream past it; otherwise the whole unpacked ``x_q`` stays resident,
filled during the first column block.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import small_all_reduce as sar
from vllm_torchtpu.kernels.megablox.gmm_v2 import silu_and_mul_bf16
from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

FP8 = jnp.float8_e4m3fn
# `fp8_linear_op._PAIR_EXPONENT_OFFSET`, which packed the pairs.
PAIR_OFFSET = 1 << 7
_LANES = 128
_SUBLANES = 8
# Interleaved [gate_b(256), up_b(256)] block width per half for fused SiluAndMul
# in `tn = 512` column tiles (2 lane tiles per half).
_INTERLEAVE_BLOCK = 256
_MESH = pl.DeviceIdType.MESH
# Rows unpacked per step of the unpack loop: one FP8 sublane tile.
_UNPACK_ROWS = 32
# Chips the block plans below were timed and checked bit for bit on.
_CHIPS = frozenset({pltpu.ChipVersion.TPU_7, pltpu.ChipVersion.TPU_7X})
# VMEM left to Mosaic beside the planned buffers.
_VMEM_HEADROOM_BYTES = 1024 * 1024
# Blocks, preferred first: rows for a resident weight; rows and columns for a
# resident x_q. On tpu7x, [2048, 12288] x [12288, 7168] ran 189.6 us at
# 512 x 512, 181.4 us at 1024 x 512 and 193.5 us at 1024 x 256 (XLA: 228.2 us).
_RESIDENT_W_ROWS = (768, 640, 512, 256)
_RESIDENT_X_ROWS = (1024, 768, 640, 512, 256)
_RESIDENT_X_COLS = (512, 1024)


class Plan(NamedTuple):
    rows: int  # row block
    cols: int  # column block
    resident_x: bool  # whole unpacked x_q in VMEM (else one row block of it)


def _vmem_bytes(m: int, k: int, plan: Plan, *, fuse_silu: bool = False) -> int:
    """VMEM of the pipelined blocks and the unpacked rows."""
    tm, tn = plan.rows, plan.cols
    out_cols = tn // 2 if fuse_silu else tn
    xp_buffers = 1 if plan.resident_x else 2
    w_buffers = 2 if plan.resident_x else 1
    return (
        xp_buffers * tm * k  # x_p blocks: k // 2 bf16 pairs per row
        + w_buffers * k * tn
        + 2 * tm * out_cols * 2  # output blocks
        + 2 * 8 * tm * 4  # x_scale blocks, one sublane tile each
        + 2 * tn * 4
        + (m if plan.resident_x else tm) * k
    )


def plan_for(
    m: int, k: int, n: int, vmem_bytes: int, *, fuse_silu: bool = False
) -> Plan | None:
    """The block plan for ``[m, k] x [k, n]`` in ``vmem_bytes`` of VMEM, or None
    when none fits.

    A resident weight (one column block, read once) comes first; otherwise the
    unpacked x_q stays resident and the weight streams in column blocks.
    """
    if k % (2 * _LANES) or n % _LANES:
        return None
    if fuse_silu and n % (2 * _INTERLEAVE_BLOCK):
        return None
    plans = [Plan(tm, n, False) for tm in _RESIDENT_W_ROWS]
    plans += [
        Plan(tm, tn, True)
        for tm in _RESIDENT_X_ROWS
        for tn in _RESIDENT_X_COLS
        if tn < n
    ]
    for plan in plans:
        if (
            m % plan.rows == 0
            and n % plan.cols == 0
            and (not fuse_silu or plan.cols % (2 * _INTERLEAVE_BLOCK) == 0)
            and _vmem_bytes(m, k, plan, fuse_silu=fuse_silu)
            <= vmem_bytes - _VMEM_HEADROOM_BYTES
        ):
            return plan
    return None


def supports_chip() -> bool:
    """Whether the current TPU chip supports the pair-prequant Pallas kernel."""
    try:
        return pltpu.get_tpu_info().chip_version in _CHIPS
    except Exception:  # noqa: BLE001 - non-TPU host
        return False


def supports(m: int, k: int, n: int, *, fuse_silu: bool = False) -> bool:
    """Whether ``pair_prequantized_matmul`` takes ``[m, k] x [k, n]`` on this
    TPU (shapes only, so callable while tracing a torch graph)."""
    info = pltpu.get_tpu_info()
    return (
        info.chip_version in _CHIPS
        and plan_for(m, k, n, info.vmem_capacity_bytes, fuse_silu=fuse_silu)
        is not None
    )


def _use_direct_xs(m: int, plan: Plan, n: int) -> bool:
    """Whether ``_collective_kernel`` transposes ``xs_all_ref`` on the fly per
    grid step instead of pre-transposing all shards once into ``xs_col_ref``
    ``[m, _LANES]``.

    Only used when each row block is visited once (``not plan.resident_x``,
    i.e. ``nj == 1``) and ``shard_m`` is a lane-aligned divisor of
    ``plan.rows``. When ``plan.resident_x`` is True (``nj > 1``, e.g.
    ``m=2048, n_out=7168`` with ``nj=14, ni=2``), pre-transposing once in
    ``_finish_scale_gather`` into a 1 MiB VMEM ``xs_col_ref`` avoids repeating
    ``nj * ni`` multi-shard transposes and concatenates.
    """
    shard_m = m // n
    return (
        not plan.resident_x
        and shard_m % _LANES == 0
        and plan.rows % shard_m == 0
    )


def _collective_vmem_bytes(
    m: int, k: int, plan: Plan, n: int, *, fuse_silu: bool = False
) -> int:
    """VMEM of the collective scale-gather kernel (single-buffered xp on
    resident_x, single-buffered xs_shard, VMEM-resident xs_all
    [n, 1, shard_m_pad], and optional xs_col [m, _LANES] when not direct_xs)."""
    tm, tn = plan.rows, plan.cols
    out_cols = tn // 2 if fuse_silu else tn
    shard_m = m // n
    shard_m_pad = -(-shard_m // _LANES) * _LANES
    direct_xs = _use_direct_xs(m, plan, n)
    xp_buffers = 1 if plan.resident_x else 2
    w_buffers = 2 if plan.resident_x else 1
    xs_vmem = (
        _SUBLANES * shard_m_pad * 4
        + n * _SUBLANES * shard_m_pad * 4
        + (0 if direct_xs else m * _LANES * 4)
    )
    return (
        xp_buffers * tm * k
        + w_buffers * k * tn
        + 2 * tm * out_cols * 2
        + xs_vmem
        + 2 * tn * 4
        + (m if plan.resident_x else tm) * k
    )


def collective_plan_for(
    m: int,
    k: int,
    n_out: int,
    n: int,
    vmem_bytes: int,
    *,
    fuse_silu: bool = False,
) -> Plan | None:
    """The block plan for ``[m, k] x [k, n_out]`` with fused n-rank scale
    gather, or None when none fits."""
    if n < 1 or m % n != 0:
        return None
    shard_m = m // n
    if shard_m % _SUBLANES != 0:
        return None
    if k % (2 * _LANES) or n_out % _LANES:
        return None
    if fuse_silu and n_out % (2 * _INTERLEAVE_BLOCK):
        return None
    plans = [Plan(tm, n_out, False) for tm in _RESIDENT_W_ROWS]
    plans += [
        Plan(tm, tn, True)
        for tm in _RESIDENT_X_ROWS
        for tn in _RESIDENT_X_COLS
        if tn < n_out
    ]
    for plan in plans:
        if (
            m % plan.rows == 0
            and n_out % plan.cols == 0
            and (not fuse_silu or plan.cols % (2 * _INTERLEAVE_BLOCK) == 0)
            and _collective_vmem_bytes(m, k, plan, n, fuse_silu=fuse_silu)
            <= vmem_bytes - _VMEM_HEADROOM_BYTES
        ):
            return plan
    return None


def _apply_interleaved_silu_mul(acc: jax.Array) -> jax.Array:
    """Applies `silu_and_mul_bf16` in VREGs to `[tm, tn]` laid out in contiguous
    `[gate_b(_INTERLEAVE_BLOCK), up_b(_INTERLEAVE_BLOCK)]` column blocks,
    returning `[tm, tn // 2]` bf16 in original channel order."""
    tn = acc.shape[1]
    nb = tn // (2 * _INTERLEAVE_BLOCK)
    if nb == 1:
        return silu_and_mul_bf16(
            acc[:, :_INTERLEAVE_BLOCK], acc[:, _INTERLEAVE_BLOCK:]
        )
    return jnp.concatenate(
        [
            silu_and_mul_bf16(
                acc[:, b * 2 * _INTERLEAVE_BLOCK : (b * 2 + 1) * _INTERLEAVE_BLOCK],
                acc[
                    :,
                    (b * 2 + 1) * _INTERLEAVE_BLOCK : (b * 2 + 2) * _INTERLEAVE_BLOCK,
                ],
            )
            for b in range(nb)
        ],
        axis=1,
    )


def _interleaved_silu_and_mul_bf16(h: jax.Array) -> jax.Array:
    """XLA fallback: applies `silu_and_mul_bf16` to `[m, 2 * inter]` laid out
    in contiguous `[gate_b(_INTERLEAVE_BLOCK), up_b(_INTERLEAVE_BLOCK)]` blocks,
    returning `[m, inter]` bf16 in original channel order."""
    m, n_out = h.shape
    blocks = n_out // (2 * _INTERLEAVE_BLOCK)
    h_blocks = h.reshape(m, blocks, 2, _INTERLEAVE_BLOCK)
    gate = h_blocks[:, :, 0, :].reshape(m, n_out // 2)
    up = h_blocks[:, :, 1, :].reshape(m, n_out // 2)
    return silu_and_mul_bf16(gate, up)


def _unpack_rows(xp_ref, xq_ref, src_row: int, dst_row, kh: int):
    """x_p rows [src_row, +_UNPACK_ROWS) -> FP8 x_q rows at dst_row."""
    pairs = xp_ref[pl.ds(src_row, _UNPACK_ROWS), :]
    u = jax.lax.bitcast_convert_type(pairs, jnp.uint16) - PAIR_OFFSET
    out = pl.ds(dst_row, _UNPACK_ROWS)
    lo = (u & 0xFF).astype(jnp.uint8)
    hi = (u >> 8).astype(jnp.uint8)
    xq_ref[out, :kh] = jax.lax.bitcast_convert_type(lo, FP8)
    xq_ref[out, kh:] = jax.lax.bitcast_convert_type(hi, FP8)


def _kernel(
    xp_ref, w_ref, xs_ref, ws_ref, o_ref, xq_ref, *, resident_x, fuse_silu: bool = False
):
    j, i = pl.program_id(0), pl.program_id(1)
    tm, tn = o_ref.shape[0], w_ref.shape[1]
    kh = xp_ref.shape[1]
    row0 = pl.multiple_of(i * tm, tm) if resident_x else 0

    def unpack():
        for r in range(0, tm, _UNPACK_ROWS):
            _unpack_rows(xp_ref, xq_ref, r, row0 + r, kh)

    if resident_x:
        pl.when(j == 0)(unpack)
    else:
        unpack()
    acc = jnp.dot(
        xq_ref[pl.ds(row0, tm), :], w_ref[...], preferred_element_type=jnp.float32
    )
    # x_scale arrives lane-dense; transposed, every column holds the row scales.
    xs = jnp.transpose(jnp.broadcast_to(xs_ref[...], (_LANES, tm)))
    acc = acc * jnp.tile(xs, (1, tn // _LANES))
    acc = acc * ws_ref[...].reshape(1, tn)
    if fuse_silu:
        o_ref[...] = _apply_interleaved_silu_mul(acc)
    else:
        o_ref[...] = acc.astype(o_ref.dtype)


def pair_prequantized_matmul(
    x_p: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    *,
    fuse_silu: bool = False,
) -> jax.Array:
    """x_p: [m, k // 2] bf16 FP8 byte pairs; x_scale: [m, 1] f32; w_q: [k, n]
    float8_e4m3fn; w_scale: [n]. Returns [m, n] bf16, or [m, n // 2] bf16 when
    ``fuse_silu`` is True (for weights interleaved in 256-col [gate, up] blocks)."""
    m, kh = x_p.shape
    k, n = w_q.shape
    vmem_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    plan = (
        plan_for(m, k, n, vmem_bytes, fuse_silu=fuse_silu) if k == 2 * kh else None
    )
    if plan is None or w_q.dtype != FP8 or x_p.dtype != jnp.bfloat16:
        raise ValueError(
            f"pair_prequantized_matmul does not take {x_p.dtype}[{m}, {kh}] pairs "
            f"x {w_q.dtype}[{k}, {n}] (fuse_silu={fuse_silu})"
        )
    tm, tn = plan.rows, plan.cols
    nj, ni = n // tn, m // tm
    out_cols = n // 2 if fuse_silu else n
    out_tn = tn // 2 if fuse_silu else tn
    if plan.resident_x:
        # After the first column block the pairs are not read again: hold the
        # last block index so no further copies are issued, and single-buffer
        # x_p to keep 12 MiB of VMEM headroom on m=2048, n=7168.
        xp_spec = pl.BlockSpec(
            (tm, kh),
            lambda j, i: (jnp.where(j == 0, i, ni - 1), 0),
            pipeline_mode=pl.Buffered(1),
        )
        w_spec = pl.BlockSpec((k, tn), lambda j, i: (0, j))
    else:
        xp_spec = pl.BlockSpec((tm, kh), lambda j, i: (i, 0))
        w_spec = pl.BlockSpec(
            (k, tn), lambda j, i: (0, j), pipeline_mode=pl.Buffered(1)
        )
    return pl.pallas_call(
        functools.partial(_kernel, resident_x=plan.resident_x, fuse_silu=fuse_silu),
        grid=(nj, ni),
        in_specs=[
            xp_spec,
            w_spec,
            pl.BlockSpec((1, tm), lambda j, i: (0, i)),
            pl.BlockSpec((tn,), lambda j, i: (j,)),
        ],
        out_specs=pl.BlockSpec((tm, out_tn), lambda j, i: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, out_cols), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((m if plan.resident_x else tm, k), FP8)],
        compiler_params=pltpu.CompilerParams(
            # The resident x_q is filled in the first column block.
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
        ),
        name=f"fp8_pair_prequant_matmul{'_silu' if fuse_silu else ''}_m{m}_n{n}_k{k}",
        # Without it XLA's scheduler prices the call at zero and stops hiding
        # collectives behind it.
        cost_estimate=pl.CostEstimate(
            flops=2 * m * n * k,
            transcendentals=m * out_cols if fuse_silu else 0,
            bytes_accessed=m * k + k * n + 2 * m * out_cols + 4 * (m + n),
        ),
    )(x_p, w_q, x_scale.reshape(1, m), w_scale.astype(jnp.float32))


def _collective_kernel(
    rank_ref,
    xp_ref,
    w_ref,
    xs_ref,
    ws_ref,
    o_ref,
    xq_ref,
    xs_all_ref,
    send_sem,
    recv_sem,
    *opt_scratch,
    resident_x: bool,
    nj: int,
    ni: int,
    n: int,
    shard_m: int,
    direct_xs: bool,
    tp_ranks: tuple[int, ...],
    chips: tuple[int | tuple[int, ...], ...] | None,
    fuse_silu: bool = False,
):
    j, i = pl.program_id(0), pl.program_id(1)
    tm, tn = o_ref.shape[0], w_ref.shape[1]
    kh = xp_ref.shape[1]
    row0 = pl.multiple_of(i * tm, tm) if resident_x else 0
    is_first = (j == 0) & (i == 0)
    is_last = (j == nj - 1) & (i == ni - 1)
    barrier = pltpu.get_barrier_semaphore() if n > 1 else None
    me = rank_ref[0]
    my_tp = sar._pick(me, tp_ranks)
    scatter_table = (
        sar.scatter_owners(chips) if chips is not None and len(chips) == n else None
    )

    def _peer(step: int):
        if scatter_table is not None:
            return sar._pick(me, [row[step - 1] for row in scatter_table])
        return jax.lax.rem(me + step, n)

    def unpack():
        for r in range(0, tm, _UNPACK_ROWS):
            _unpack_rows(xp_ref, xq_ref, r, row0 + r, kh)

    # Signal barrier and stage own scale shard before unpack() so the barrier
    # round-trip hides behind _unpack_rows.
    @pl.when(is_first)
    def _barrier_signal():
        if n > 1:
            for d in range(n):
                pl.semaphore_signal(
                    barrier, inc=1, device_id=(d,), device_id_type=_MESH
                )
        xs_all_ref[my_tp] = xs_ref[...]

    if resident_x:
        pl.when(j == 0)(unpack)
    else:
        unpack()

    # Wait barrier and launch 1-round VMEM remote DMAs of this rank's scale
    # shard (farthest hops first) before jnp.dot so DMAs hide behind the first
    # GEMM tile.
    @pl.when(is_first)
    def _launch_scale_gather():
        if n > 1:
            pl.semaphore_wait(barrier, n)
            my_slot = xs_all_ref.at[my_tp]
            for step in range(1, n):
                t = _peer(step)
                pltpu.make_async_remote_copy(
                    my_slot,
                    my_slot,
                    send_sem.at[step],
                    recv_sem.at[me],
                    device_id=(t,),
                    device_id_type=_MESH,
                ).start()

    acc = jnp.dot(
        xq_ref[pl.ds(row0, tm), :], w_ref[...], preferred_element_type=jnp.float32
    )

    # Wait peer receives before scaling acc. When not direct_xs (resident_x with
    # multiple column blocks, or shard_m not a lane-aligned divisor of tm),
    # transpose the gathered shards once into xs_col_ref [m, 128].
    @pl.when(is_first)
    def _finish_scale_gather():
        if n > 1:
            for s in range(n):
                s_tp = tp_ranks[s]

                @pl.when(s != me)
                def _wait_peer():
                    dst = xs_all_ref.at[s_tp]
                    pltpu.make_async_copy(dst, dst, recv_sem.at[s]).wait_recv()

        if not direct_xs:
            (xs_col_ref,) = opt_scratch
            shard_m_pad = xs_all_ref.shape[2]
            for r in range(n):
                v = jnp.transpose(
                    jnp.broadcast_to(xs_all_ref[r], (_LANES, shard_m_pad))
                )
                xs_col_ref[r * shard_m : (r + 1) * shard_m, :] = (
                    v if shard_m == shard_m_pad else v[:shard_m, :]
                )

    if direct_xs:
        reps = tm // shard_m
        if reps == 1:
            xs = jnp.transpose(jnp.broadcast_to(xs_all_ref[i], (_LANES, shard_m)))
        else:
            xs = jnp.concatenate(
                [
                    jnp.transpose(
                        jnp.broadcast_to(xs_all_ref[i * reps + s], (_LANES, shard_m))
                    )
                    for s in range(reps)
                ],
                axis=0,
            )
    else:
        (xs_col_ref,) = opt_scratch
        xs_row0 = row0 if resident_x else pl.multiple_of(i * tm, tm)
        xs = xs_col_ref[pl.ds(xs_row0, tm), :]
    acc = acc * jnp.tile(xs, (1, tn // _LANES))
    acc = acc * ws_ref[...].reshape(1, tn)
    if fuse_silu:
        o_ref[...] = _apply_interleaved_silu_mul(acc)
    else:
        o_ref[...] = acc.astype(o_ref.dtype)

    @pl.when(is_last)
    def _wait_sends():
        if n > 1:
            my_slot = xs_all_ref.at[my_tp]
            for step in range(1, n):
                t = _peer(step)
                pltpu.make_async_remote_copy(
                    my_slot,
                    my_slot,
                    send_sem.at[step],
                    recv_sem.at[me],
                    device_id=(t,),
                    device_id_type=_MESH,
                ).wait_send()


def pair_prequantized_matmul_gather_scales(
    x_p: jax.Array,
    x_scale_shard: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    rank: jax.Array,
    *,
    axis_name: str,
    n: int,
    tp_ranks: tuple[int, ...],
    chips: tuple[int | tuple[int, ...], ...] | None = None,
    fuse_silu: bool = False,
) -> jax.Array:
    """Per-rank body (inside shard_map over an n-rank 1-D TP mesh): computes
    ``pair_prequantized_matmul(x_p, all_gather_tp(x_scale_shard), w_q, w_scale)``
    with the f32 row-scale all-gather fused inside the Pallas kernel via 1-round
    VMEM remote DMAs overlapped with ``_unpack_rows`` and the first ``jnp.dot``.

    When ``fuse_silu`` is True, ``w_q`` and ``w_scale`` are interleaved in
    contiguous 256-column ``[gate_b, up_b]`` blocks and the kernel applies
    ``silu_and_mul_bf16`` in VREGs, writing half-width ``bf16[m, n_out // 2]``
    in the original channel order directly to HBM.

    Single-buffers ``xp_spec`` when ``plan.resident_x`` is True (``x_p`` is only
    read on ``j == 0``), keeping ~11.9-13.9 MiB of VMEM headroom on
    ``m=2048, n=7168`` while keeping ``w_spec`` and ``out_spec`` double-buffered.

    Falls back to ``lax.all_gather`` + XLA packed matmul on shapes without a
    collective block plan (e.g., ``m=4096, n=7168``).
    """
    m, kh = x_p.shape
    k, n_out = w_q.shape
    info = pltpu.get_tpu_info()
    vmem_bytes = info.vmem_capacity_bytes
    plan = (
        collective_plan_for(m, k, n_out, n, vmem_bytes, fuse_silu=fuse_silu)
        if info.chip_version in _CHIPS
        and k == 2 * kh
        and w_q.dtype == FP8
        and x_p.dtype == jnp.bfloat16
        and x_scale_shard.shape == (m // n, 1)
        else None
    )
    if plan is None:
        by_mesh = jax.lax.all_gather(x_scale_shard, axis_name, axis=0)
        inv = tuple(tp_ranks.index(r) for r in range(n))
        x_scale = jnp.take(by_mesh, jnp.asarray(inv, jnp.int32), axis=0).reshape(m, 1)
        u = jax.lax.bitcast_convert_type(x_p, jnp.uint16) - PAIR_OFFSET
        lo = (u & 0xFF).astype(jnp.uint8)
        hi = (u >> 8).astype(jnp.uint8)
        x_q = jax.lax.bitcast_convert_type(jnp.concatenate([lo, hi], axis=1), FP8)
        out = xla_prequantized_matmul(
            x_q, x_scale, w_q, w_scale, out_dtype=jnp.bfloat16
        )
        return _interleaved_silu_and_mul_bf16(out) if fuse_silu else out

    tm, tn = plan.rows, plan.cols
    nj, ni = n_out // tn, m // tm
    out_cols = n_out // 2 if fuse_silu else n_out
    out_tn = tn // 2 if fuse_silu else tn
    shard_m = m // n
    shard_m_pad = -(-shard_m // _LANES) * _LANES
    direct_xs = _use_direct_xs(m, plan, n)
    xs_in = x_scale_shard.astype(jnp.float32).reshape(1, shard_m)
    if shard_m_pad != shard_m:
        xs_in = jnp.pad(xs_in, ((0, 0), (0, shard_m_pad - shard_m)))

    if plan.resident_x:
        # After the first column block the pairs are not read again: single-
        # buffer xp_spec to drop VMEM by 12 MiB on m=2048, n=7168 while keeping
        # w_spec and out_spec double-buffered.
        xp_spec = pl.BlockSpec(
            (tm, kh),
            lambda j, i, _: (jnp.where(j == 0, i, ni - 1), 0),
            pipeline_mode=pl.Buffered(1),
        )
        w_spec = pl.BlockSpec((k, tn), lambda j, i, _: (0, j))
    else:
        xp_spec = pl.BlockSpec((tm, kh), lambda j, i, _: (i, 0))
        w_spec = pl.BlockSpec(
            (k, tn), lambda j, i, _: (0, j), pipeline_mode=pl.Buffered(1)
        )
    xs_spec = pl.BlockSpec(
        (1, shard_m_pad), lambda j, i, _: (0, 0), pipeline_mode=pl.Buffered(1)
    )
    ws_spec = pl.BlockSpec((tn,), lambda j, i, _: (j,))
    out_spec = pl.BlockSpec((tm, out_tn), lambda j, i, _: (i, j))

    scratch_shapes = [
        pltpu.VMEM((m if plan.resident_x else tm, k), FP8),
        pltpu.VMEM((n, 1, shard_m_pad), jnp.float32),
        pltpu.SemaphoreType.DMA((n,)),
        pltpu.SemaphoreType.DMA((n,)),
    ]
    if not direct_xs:
        scratch_shapes.append(pltpu.VMEM((m, _LANES), jnp.float32))

    collective = {"collective_id": sar.COLLECTIVE_ID} if n > 1 else {}
    return pl.pallas_call(
        functools.partial(
            _collective_kernel,
            resident_x=plan.resident_x,
            nj=nj,
            ni=ni,
            n=n,
            shard_m=shard_m,
            direct_xs=direct_xs,
            tp_ranks=tp_ranks,
            chips=chips,
            fuse_silu=fuse_silu,
        ),
        out_shape=jax.ShapeDtypeStruct((m, out_cols), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nj, ni),
            in_specs=[xp_spec, w_spec, xs_spec, ws_spec],
            out_specs=out_spec,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
            **collective,
        ),
        name=(
            f"fp8_pair_prequant_scale_gather{'_silu' if fuse_silu else ''}"
            f"_m{m}_n{n_out}_k{k}_tp{n}"
        ),
        # Without it XLA's scheduler prices the call at zero and stops hiding
        # collectives behind it.
        cost_estimate=pl.CostEstimate(
            flops=2 * m * n_out * k,
            transcendentals=m * out_cols if fuse_silu else 0,
            bytes_accessed=m * k + k * n_out + 2 * m * out_cols + 4 * (m + n_out),
        ),
    )(
        rank.reshape((1,)).astype(jnp.int32),
        x_p,
        w_q,
        xs_in,
        w_scale.astype(jnp.float32),
    )
