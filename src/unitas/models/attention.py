"""Attention kernels for query groups with a shared set of visible keys."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property, lru_cache

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def flash_attention_available(device: torch.device, head_dim: int = 64) -> bool:
    """Check the optional NVIDIA extension and both kernels on this device."""
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device)[0] < 8
        or head_dim > 256
        or head_dim % 8
    ):
        return False
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func

        with torch.inference_mode():
            q = torch.zeros(1, 2, 1, head_dim, device=device, dtype=torch.bfloat16)
            offsets = torch.tensor([0, 2], device=device, dtype=torch.int32)
            flash_attn_func(q, q, q)
            flash_attn_varlen_func(q[0], q[0], q[0], offsets, offsets, 2, 2)
            torch.cuda.synchronize(device)
    except torch.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        log.info("FlashAttention 2 is unavailable on %s: %s", device, error)
        return False
    return True


def resolve_backend(requested: str, device: torch.device, *, bf16: bool, head_dim: int) -> str:
    if requested not in {"auto", "sdpa", "flash_attention_2"}:
        raise ValueError(f"Unknown decoder attention backend: {requested}")
    if requested == "sdpa":
        return requested
    if bf16 and flash_attention_available(device, head_dim):
        return "flash_attention_2"
    if requested == "flash_attention_2":
        raise RuntimeError(f"FlashAttention 2 is unavailable for this precision on {device}")
    return "sdpa"


@dataclass(frozen=True)
class KeyPadding:
    """Boolean [batch, keys] validity for one query group, shared across blocks."""

    valid: torch.Tensor

    @cached_property
    def packed(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        lengths = self.valid.sum(dim=1, dtype=torch.int32)
        if (lengths == 0).any():
            # Use SDPA for this group so fully masked rows yield zeros.
            return None
        indices = self.valid.reshape(-1).nonzero(as_tuple=False).flatten()
        offsets = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        return indices, offsets


def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    padding: KeyPadding | None = None,
    backend: str = "sdpa",
    dropout: float = 0.0,
) -> torch.Tensor:
    """Attend from a group of queries to its visible K/V, all shaped [B, H, T, D]."""
    batch, heads, queries, width = q.shape
    keys = k.shape[2]
    if padding is not None and padding.valid.shape != (batch, keys):
        raise ValueError(f"Key mask must cover all {(batch, keys)} keys, including cached keys")
    if queries == 0:
        return q
    if backend == "flash_attention_2" and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        from flash_attn import flash_attn_func, flash_attn_varlen_func

        if padding is None and keys:
            return flash_attn_func(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                dropout_p=dropout,
            ).transpose(1, 2)
        packed = padding.packed if padding is not None else None
        if packed is not None:
            selected, key_offsets = packed
            query_offsets = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * queries
            packed_q = q.transpose(1, 2).reshape(batch * queries, heads, width).contiguous()
            packed_k = (
                k.transpose(1, 2).reshape(batch * keys, heads, width).index_select(0, selected)
            )
            packed_v = (
                v.transpose(1, 2).reshape(batch * keys, heads, width).index_select(0, selected)
            )
            output = flash_attn_varlen_func(
                packed_q,
                packed_k,
                packed_v,
                query_offsets,
                key_offsets,
                queries,
                keys,
                dropout_p=dropout,
                causal=False,
            )
            return output.reshape(batch, queries, heads, width).transpose(1, 2)
    mask = None if padding is None else padding.valid[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
