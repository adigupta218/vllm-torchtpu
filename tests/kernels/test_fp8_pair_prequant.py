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
"""Tests for the byte-pair FP8 pre-quantized matmul (fp8_pair_prequant)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import fp8_pair_prequant, util

FP8 = jnp.float8_e4m3fn


def _operands(m, k, n, seed=0):
    """Residual-like rows (a few outlier channels) quantized per row and packed
    as `fp8_linear_op._pack_fp8_pairs` packs them; a per-channel FP8 weight."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k)).astype(np.float32)
    x[:, rng.choice(k, 16, replace=False)] *= 30.0
    x_q, x_s = util.quantize_tensor(jnp.asarray(x, jnp.bfloat16), FP8)
    u = jax.lax.bitcast_convert_type(x_q, jnp.uint8).astype(jnp.uint16)
    pairs = (u[:, : k // 2] | (u[:, k // 2 :] << 8)) + fp8_pair_prequant.PAIR_OFFSET
    x_p = jax.lax.bitcast_convert_type(pairs, jnp.bfloat16)
    w = np.clip(rng.standard_normal((k, n)) * 64.0, -448.0, 448.0)
    w_q = jnp.asarray(w, FP8)
    w_s = jnp.asarray(rng.uniform(0.5, 1.5, n) * 1e-3, jnp.float32)
    return x_p, x_s.astype(jnp.float32), w_q, w_s


def _xla(x_p, x_s, w_q, w_s):
    """The XLA path the kernel replaces: unpack fusion + prequantized matmul."""
    u = jax.lax.bitcast_convert_type(x_p, jnp.uint16) - fp8_pair_prequant.PAIR_OFFSET
    x_q = jnp.concatenate([(u & 0xFF).astype(jnp.uint8), (u >> 8).astype(jnp.uint8)], 1)
    x_q = jax.lax.bitcast_convert_type(x_q, FP8)
    return util.xla_prequantized_matmul(x_q, x_s, w_q, w_s, out_dtype=jnp.bfloat16)


# A tpu7x TensorCore's VMEM.
_VMEM_BYTES = 64 * 1024 * 1024


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "m,k,n,plan",
    [
        # Mistral 3 sequence-parallel chunks at TP8: qkv_proj, gate_up_proj.
        (2048, 12288, 1792, fp8_pair_prequant.Plan(512, 1792, False)),
        (2048, 12288, 7168, fp8_pair_prequant.Plan(1024, 512, True)),
        (1536, 12288, 1792, fp8_pair_prequant.Plan(768, 1792, False)),
        (1536, 12288, 7168, fp8_pair_prequant.Plan(768, 512, True)),
        (1280, 12288, 1792, fp8_pair_prequant.Plan(640, 1792, False)),
        (1280, 12288, 7168, fp8_pair_prequant.Plan(640, 512, True)),
        (1024, 12288, 1792, fp8_pair_prequant.Plan(512, 1792, False)),
        (1024, 12288, 7168, fp8_pair_prequant.Plan(1024, 512, True)),
        (2048, 5376, 5376, fp8_pair_prequant.Plan(512, 5376, False)),
        (512, 1024, 256, fp8_pair_prequant.Plan(512, 256, False)),
        # Not aligned to the lanes or to a row block, or too large for VMEM.
        (2048, 12288, 1800, None),
        (2048, 12160, 1792, None),
        (100, 1024, 256, None),
        (8192, 12288, 7168, None),
    ],
)
def test_plan_for(m, k, n, plan):
    assert fp8_pair_prequant.plan_for(m, k, n, _VMEM_BYTES) == plan


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "m,k,n,tp,plan,want_direct_xs",
    [
        # Mistral 3 sequence-parallel chunks at TP8 (bucket-8192/6144/5120/4096).
        (2048, 12288, 1792, 8, fp8_pair_prequant.Plan(512, 1792, False), True),
        (2048, 12288, 7168, 8, fp8_pair_prequant.Plan(1024, 512, True), False),
        (1536, 12288, 1792, 8, fp8_pair_prequant.Plan(768, 1792, False), False),
        (1536, 12288, 7168, 8, fp8_pair_prequant.Plan(768, 512, True), False),
        (1280, 12288, 1792, 8, fp8_pair_prequant.Plan(640, 1792, False), False),
        (1280, 12288, 7168, 8, fp8_pair_prequant.Plan(640, 512, True), False),
        (1024, 12288, 1792, 8, fp8_pair_prequant.Plan(512, 1792, False), True),
        (1024, 12288, 7168, 8, fp8_pair_prequant.Plan(1024, 512, True), False),
        (4096, 12288, 1792, 8, fp8_pair_prequant.Plan(512, 1792, False), True),
        (4096, 12288, 7168, 8, None, None),
        # Self-test shapes at TP8 (direct_xs=False and direct_xs=True).
        (512, 1024, 256, 8, fp8_pair_prequant.Plan(512, 256, False), False),
        (1024, 1024, 256, 8, fp8_pair_prequant.Plan(512, 256, False), True),
    ],
)
def test_collective_plan_for(m, k, n, tp, plan, want_direct_xs):
    assert fp8_pair_prequant.collective_plan_for(m, k, n, tp, _VMEM_BYTES) == plan
    if plan is not None:
        assert fp8_pair_prequant._use_direct_xs(m, plan, tp) is want_direct_xs
    if plan is not None and plan.resident_x:
        # Single-buffered xp_spec (even with pre-transposed xs_col_ref) leaves
        # >= 11 MiB of VMEM headroom on m=2048, n=7168.
        assert (
            fp8_pair_prequant._collective_vmem_bytes(m, k, plan, tp)
            <= _VMEM_BYTES - 11 * 1024 * 1024
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "m,k,n,tp,plan",
    [
        (2048, 12288, 7168, 8, fp8_pair_prequant.Plan(1024, 512, True)),
        (1536, 12288, 7168, 8, fp8_pair_prequant.Plan(768, 512, True)),
        (1280, 12288, 7168, 8, fp8_pair_prequant.Plan(640, 512, True)),
        (1024, 12288, 7168, 8, fp8_pair_prequant.Plan(1024, 512, True)),
        # Self-test shapes at TP8 (n_out=512 = 1 interleaved [gate_256, up_256] block).
        (512, 1024, 512, 8, fp8_pair_prequant.Plan(512, 512, False)),
        (1024, 1024, 512, 8, fp8_pair_prequant.Plan(512, 512, False)),
        # Not divisible by 512 (2 * 256): rejected for fuse_silu.
        (512, 1024, 256, 8, None),
        (2048, 12288, 1792, 8, None),
    ],
)
def test_collective_plan_for_fuse_silu(m, k, n, tp, plan):
    assert (
        fp8_pair_prequant.collective_plan_for(m, k, n, tp, _VMEM_BYTES, fuse_silu=True)
        == plan
    )
    if plan is not None and plan.resident_x:
        # Half-width output (tm, 256) frees 1 MiB of VMEM vs full-width (tm, 512).
        assert (
            fp8_pair_prequant._collective_vmem_bytes(
                m, k, plan, tp, fuse_silu=True
            )
            <= _VMEM_BYTES - 12 * 1024 * 1024
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "m,k,n",
    [
        (2048, 12288, 1792),
        (2048, 12288, 7168),
        (1536, 12288, 1792),
        (1536, 12288, 7168),
        (1280, 12288, 1792),
        (1280, 12288, 7168),
        # Another sequence-parallel model's gate_up_proj (Gemma 4 31B at TP8).
        (2048, 5376, 5376),
        (512, 1024, 256),
    ],
)
def test_matches_xla_bitwise(m, k, n):
    """Bit for bit the XLA unpack + matmul program, each jitted alone."""
    args = _operands(m, k, n)
    out = jax.jit(fp8_pair_prequant.pair_prequantized_matmul)(*args)
    ref = jax.jit(_xla)(*args)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16)),
    )


@pytest.mark.tpu_test
def test_rejects_unplanned_shape():
    m, k, n = 2048, 12288, 1800
    assert not fp8_pair_prequant.supports(m, k, n)
    with pytest.raises(ValueError, match="does not take"):
        fp8_pair_prequant.pair_prequantized_matmul(
            jnp.zeros((m, k // 2), jnp.bfloat16),
            jnp.ones((m, 1), jnp.float32),
            jnp.zeros((k, n), FP8),
            jnp.ones((n,), jnp.float32),
        )
