"""Metal kernels of TinyASR's Zipformer2 encoder, as PyTorch ops on MPS tensors (float32, contiguous)."""

from typing import Optional

import torch

from . import layers
from ._ops import ops

NO_ACT, SWOOSH_L, SWOOSH_R = 0, 1, 2


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, act: int = NO_ACT) -> torch.Tensor:
    """act(x W^T + b), with the bias and activation applied in the same kernel."""
    out = x.new_empty(x.shape[:-1] + (weight.shape[0],))
    ops.linear(out, x, weight, bias, act)
    return out


def attn_weights(y: torch.Tensor, pos: torch.Tensor, heads: int, query_head_dim: int, pos_head_dim: int) -> torch.Tensor:
    """Attention weights heads x t x t: content and relative position scores, then softmax."""
    t = y.shape[0]
    out = y.new_empty((heads, t, t))
    ops.attn_weights(out, y, pos, heads, query_head_dim, pos_head_dim)
    return out


def attn_apply(weights: torch.Tensor, v: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    out = v.new_empty((v.shape[0], heads * head_dim))
    ops.attn_apply(out, weights, v, heads, head_dim, v.shape[1], 0)
    return out


def glu(z: torch.Tensor) -> torch.Tensor:
    d = z.shape[1] // 2
    out = z.new_empty((z.shape[0], d))
    ops.glu(out, z, d)
    return out


def bias_norm(x: torch.Tensor, bias: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    ops.bias_norm(out, bias, log_scale)
    return out


__all__ = ["layers", "linear", "attn_weights", "attn_apply", "glu", "bias_norm", "NO_ACT", "SWOOSH_L", "SWOOSH_R"]
