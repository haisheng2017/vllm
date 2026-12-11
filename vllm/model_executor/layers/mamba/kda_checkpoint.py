# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

TritonKDACheckpointSpec = tuple[tuple[int, ...], torch.dtype]

# The Triton chunk kernel sees the recurrent state only at chunk boundaries.
_KDA_PREFILL_CHECKPOINT_ALIGNMENT = {"flashkda": 16, "triton": FLA_CHUNK_SIZE}


def kda_prefill_checkpoint_alignment(backend: str) -> int | None:
    return _KDA_PREFILL_CHECKPOINT_ALIGNMENT.get(backend)


def reserve_triton_kda_checkpoint_buffer(
    vllm_config: VllmConfig, num_heads: int, head_dim: int, dtype: torch.dtype
) -> TritonKDACheckpointSpec:
    """Reserve the `[max_num_seqs, H, V, K]` workspace buffer the Triton chunk
    kernel stores checkpoint states into; profiling skips attention, so the
    layer reserves it before the KV cache is sized."""
    max_seqs = vllm_config.scheduler_config.max_num_seqs
    spec = ((max_seqs, num_heads, head_dim, head_dim), dtype)
    if is_workspace_manager_initialized():
        current_workspace_manager().get_simultaneous(spec)
    return spec


def get_triton_kda_checkpoint_buffer(
    checkpoint: MambaPrefillCheckpointMetadata | None,
    spec: TritonKDACheckpointSpec | None,
    num_seqs: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The `checkpoint_state` and `checkpoint_offsets` to pass the Triton chunk
    kernel, or `None`s when the batch has no checkpoint."""
    if checkpoint is None:
        return None, None
    assert spec is not None
    (checkpoint_state,) = current_workspace_manager().get_simultaneous(spec)
    return checkpoint_state[:num_seqs], checkpoint.checkpoint_offsets


@dataclass(frozen=True)
class FlashKDAPrefillCheckpointExporter(MambaPrefillCheckpointExporter):
    """Store KDA (FlashKDA or Triton) recurrent and convolution checkpoint states."""

    state_len: int | None = None

    def export(
        self,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        raw_qkv: torch.Tensor,
        conv_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        recurrent_checkpoint: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> None:
        state_len = (
            self.state_len if self.state_len is not None else conv_state.shape[-1]
        )
        width = raw_qkv.shape[-1]
        has_recurrent = recurrent_checkpoint is not None
        if recurrent_checkpoint is None:
            # Unread placeholders for the recurrent pointers.
            recurrent_checkpoint = recurrent_state = conv_state
            recurrent_row_size = 0
        else:
            assert recurrent_state is not None
            recurrent_row_size = recurrent_checkpoint[0].numel()
        block_size = 256
        store_cache_checkpoints_kernel[
            (
                checkpoint.checkpoint_offsets.numel(),
                triton.cdiv(max(width * state_len, recurrent_row_size), block_size),
            )
        ](
            raw_qkv,
            conv_state,
            recurrent_checkpoint,
            recurrent_state,
            cu_seqlens,
            checkpoint.checkpoint_offsets,
            checkpoint.state_indices,
            raw_qkv.stride(0),
            raw_qkv.stride(1),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            recurrent_checkpoint.stride(0),
            recurrent_state.stride(0),
            checkpoint.checkpoint_offsets.stride(0),
            state_len,
            width,
            recurrent_row_size,
            NULL_BLOCK_ID,
            has_recurrent,
            block_size,
        )


@triton.jit
def store_cache_checkpoints_kernel(
    x_ptr,
    conv_state_ptr,
    recurrent_checkpoint_ptr,
    recurrent_state_ptr,
    query_start_loc_ptr,
    checkpoint_offsets_ptr,
    checkpoint_state_indices_ptr,
    x_stride_0,
    x_stride_1,
    state_stride_0,
    state_stride_1,
    state_stride_2,
    checkpoint_stride_0,
    recurrent_state_stride_0,
    checkpoint_offset_stride,
    STATE_LEN: tl.constexpr,
    WIDTH: tl.constexpr,
    RECURRENT_ROW_SIZE: tl.constexpr,
    NULL_STATE_IDX: tl.constexpr,
    HAS_RECURRENT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    state_idx = tl.load(checkpoint_state_indices_ptr + seq_idx).to(tl.int64)
    checkpoint_offset = tl.load(
        checkpoint_offsets_ptr + seq_idx * checkpoint_offset_stride
    )
    valid_checkpoint = (state_idx != NULL_STATE_IDX) & (checkpoint_offset > 0)
    # Only the leading programs cover conv columns; the rest skip the window.
    if tl.program_id(1) * BLOCK_SIZE < WIDTH * STATE_LEN:
        valid_conv = (
            (cols < WIDTH * STATE_LEN)
            & valid_checkpoint
            & (checkpoint_offset >= STATE_LEN)
        )
        width_idx = cols // STATE_LEN
        history_idx = cols % STATE_LEN
        checkpoint_end = tl.load(query_start_loc_ptr + seq_idx) + checkpoint_offset
        token_idx = checkpoint_end - STATE_LEN + history_idx
        values = tl.load(
            x_ptr + token_idx * x_stride_0 + width_idx * x_stride_1,
            mask=valid_conv,
        )
        tl.store(
            conv_state_ptr
            + state_idx * state_stride_0
            + width_idx * state_stride_1
            + history_idx * state_stride_2,
            values,
            mask=valid_conv,
        )

    if HAS_RECURRENT:
        valid_recurrent = (cols < RECURRENT_ROW_SIZE) & valid_checkpoint
        recurrent = tl.load(
            recurrent_checkpoint_ptr + seq_idx * checkpoint_stride_0 + cols,
            mask=valid_recurrent,
        )
        tl.store(
            recurrent_state_ptr + state_idx * recurrent_state_stride_0 + cols,
            recurrent,
            mask=valid_recurrent,
        )