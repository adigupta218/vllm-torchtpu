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
"""Model-independent sequence-parallel helpers for dense tensor-parallel layers.

Instead of all-reducing each row-parallel linear's partial sum and repeating
RMSNorms, residual adds, and FP8 quantization across all TP ranks, sequence
parallelism reduce-scatters the partial sums along the token axis, runs the
per-token ops on `num_tokens // tp_size` tokens per rank, and all-gathers the
1-byte FP8 activations and f32 row scales for the next column-parallel linear.
"""

from collections.abc import Callable
from typing import cast

import torch
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu import env_override
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

# Measured on tpu7x at TP=8 with Gemma 4 31B (2-round ABBA pure-prefill medians):
# XLA sequence parallelism regresses at 16 rows/rank (`128` tokens, +1.3%),
# saves sub-millisecond at 32 rows/rank (`256` tokens, -5.2%), and wins clearly
# at 64–128+ rows/rank (`512` tokens -13.2%, `1024` tokens -24.0%). 128 rows/rank
# (`1024` at TP=8) matches the 128-row TPU tile / streaming-RS block size while
# keeping smaller decode/chunk steps on all-reduce (or single-shot VMEM RS+AG).
MIN_TOKENS_PER_RANK = 128

_SC_ALL_GATHER_MIN_BYTES_FLAG = (
    "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes"
)
_SC_ALL_GATHER_OFFLOAD_FLAG = (
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather"
)


def _gathers_fp8_as_pairs(num_tokens: int | torch.SymInt, hidden: int) -> bool:
    """Whether to all-gather FP8 rows as bfloat16 byte pairs: libtpu runs a
    1-byte all-gather on the TensorCore, synchronously, but offloads a 16-bit
    one to the SparseCore when its output reaches the threshold libtpu gets
    (`env_override.py` sets it per chip family), unless that offload is off."""
    min_bytes = env_override.libtpu_flag_value(_SC_ALL_GATHER_MIN_BYTES_FLAG)
    offload = env_override.libtpu_flag_value(_SC_ALL_GATHER_OFFLOAD_FLAG)
    return (
        min_bytes is not None
        and (offload is None or offload.lower() not in ("false", "0"))
        and int(min_bytes) > 0
        and hidden % 256 == 0
        and num_tokens * hidden >= int(min_bytes)
    )


def validate_fp8_linear_for_sp(
    linear: LinearBase, *, min_tokens: int = 1
) -> VllmFp8LinearMethodTPU:
    """Validates at layer init that `linear` uses bias-free per-channel FP8 on
    every bucket of at least `min_tokens` tokens (the smallest one the caller
    runs sequence parallel)."""
    quant_method = linear.quant_method
    if not isinstance(quant_method, VllmFp8LinearMethodTPU):
        raise NotImplementedError(
            f"{linear.prefix}: tpu_dense_sequence_parallel requires "
            f"VllmFp8LinearMethodTPU, got {type(quant_method).__name__}"
        )
    quant_method.validate_prequantized_config(linear, min_rows=min_tokens)
    return quant_method


def use_sequence_parallel(num_tokens: int | torch.SymInt, tp_size: int) -> bool:
    """Whether a padded `num_tokens` bucket runs on the sequence-parallel path."""
    return (
        shape_variants.can_branch_on_token_count()
        and num_tokens % tp_size == 0
        and num_tokens // tp_size >= MIN_TOKENS_PER_RANK
    )


def slice_token_shard(
    x: torch.Tensor,
    num_tokens: int | torch.SymInt,
    tp_rank: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    """Slices this rank's contiguous token shard from replicated `[num_tokens, ...]`.

    `tp_rank` is a 1-element int32 per-rank buffer rather than a Python `int` so
    every TP rank traces the same FX graph and fingerprint for peer replay.
    """
    shard_tokens = num_tokens // tp_size
    sharded = x.reshape(tp_size, shard_tokens, *x.shape[1:])
    return torch.index_select(sharded, 0, tp_rank).squeeze(0)


def replicated_tokens(
    x: torch.Tensor,
    num_tokens: int | torch.SymInt,
    tp_rank: torch.Tensor,
) -> torch.Tensor:
    """Returns replicated `[num_tokens, ...]` while lifting the same symbolic
    token count and rank buffer placeholder as `slice_token_shard`."""
    narrowed = x.narrow(0, 0, num_tokens)
    return torch.index_select(narrowed.unsqueeze(0), 0, tp_rank * 0).squeeze(0)


def _uses_sp_nd_collectives(x: torch.Tensor) -> bool:
    if x.ndim != 2:
        return False
    from vllm_torchtpu.distributed import small_all_reduce

    if not small_all_reduce.sp_collectives_armed():
        return False
    from vllm.distributed import get_tp_group

    ranks = tuple(int(r) for r in get_tp_group().ranks)
    return small_all_reduce.sp_collectives_supported(ranks)


def all_gather_tokens(
    x_shard: torch.Tensor, num_tokens: int | torch.SymInt
) -> torch.Tensor:
    """All-gathers token shards across TP ranks, preserving symbolic `num_tokens`.

    When ascending-device-id `jax.shard_map` SP collectives are armed on the
    small-all-reduce mesh, routes through `pallas::sp_nd_all_gather` so XLA
    emits a native ascending-replica-group 2D/ND SparseCore all-gather.
    """
    if _uses_sp_nd_collectives(x_shard):
        from vllm_torchtpu.distributed import small_all_reduce

        return small_all_reduce.sp_all_gather(x_shard).narrow(0, 0, num_tokens)
    return tensor_model_parallel_all_gather(x_shard, 0).narrow(0, 0, num_tokens)


def reduce_scatter_tokens(
    x: torch.Tensor,
    fallback: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Reduce-scatters token rows across TP ranks along dim 0.

    When ascending-device-id `jax.shard_map` SP collectives are armed on the
    small-all-reduce mesh, routes through `pallas::sp_nd_reduce_scatter` so XLA
    emits a native ascending-replica-group 2D/ND SparseCore reduce-scatter.
    """
    if _uses_sp_nd_collectives(x):
        from vllm_torchtpu.distributed import small_all_reduce

        return small_all_reduce.sp_reduce_scatter(x)
    fn = tensor_model_parallel_reduce_scatter if fallback is None else fallback
    return fn(x, 0)


def apply_prequantized_fp8_linear(
    linear: LinearBase, x_q: torch.Tensor, x_scale: torch.Tensor
) -> torch.Tensor:
    """Applies `linear`'s pre-quantized FP8 matmul to `(x_q, x_scale)`.

    `linear` must have passed `validate_fp8_linear_for_sp` at layer init.
    """
    quant_method = cast("VllmFp8LinearMethodTPU", linear.quant_method)
    return quant_method.apply_prequantized(linear, x_q, x_scale)


def apply_prequantized_fp8_linear_silu_mul(
    linear: LinearBase, x_q: torch.Tensor, x_scale: torch.Tensor
) -> torch.Tensor:
    """Applies `linear`'s interleaved gate|up pre-quantized FP8 matmul with
    fused `SiluAndMul` to `(x_q, x_scale)`, returning `[m, inter]`."""
    quant_method = cast("VllmFp8LinearMethodTPU", linear.quant_method)
    return quant_method.apply_prequantized_silu_mul(linear, x_q, x_scale)


def _uses_fused_scale_gather(packed: bool) -> bool:
    if not packed:
        return False
    from vllm_torchtpu.distributed import small_all_reduce

    if not small_all_reduce.pair_prequant_scale_gather_armed():
        return False
    from vllm.distributed import get_tp_group

    ranks = tuple(int(r) for r in get_tp_group().ranks)
    return small_all_reduce.pair_prequant_scale_gather_supported(ranks)


def quantize_all_gather(
    x_shard: torch.Tensor, num_tokens: int | torch.SymInt
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes `x_shard` to FP8 and all-gathers the rows (as byte pairs when
    `_gathers_fp8_as_pairs`) and their scales across TP, for
    `apply_prequantized_fp8_linear`.

    When the collective pair-prequant kernel is armed on packed activations,
    skips the synchronous TensorCore `x_scale` all-gather and returns this
    rank's local `x_scale_shard` so the Pallas matmul gathers scales via
    1-round VMEM remote DMAs overlapped with unpack and the first GEMM tile,
    keeping `x_p` byte-identical.
    """
    packed = _gathers_fp8_as_pairs(num_tokens, x_shard.shape[-1])
    x_q_shard, x_scale_shard = fp8_linear_op.quantize_fp8_activations(
        x_shard, packed=packed
    )
    gathered_x = all_gather_tokens(x_q_shard, num_tokens)
    if _uses_fused_scale_gather(packed):
        return gathered_x, x_scale_shard
    return gathered_x, all_gather_tokens(x_scale_shard, num_tokens)


def quantize_all_gather_linear(
    linear: LinearBase, x_shard: torch.Tensor, num_tokens: int | torch.SymInt
) -> torch.Tensor:
    """Quantizes `x_shard` to FP8, all-gathers across TP, and applies `linear`."""
    return apply_prequantized_fp8_linear(
        linear, *quantize_all_gather(x_shard, num_tokens)
    )
