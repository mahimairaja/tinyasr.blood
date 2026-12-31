"""Kernel forwards for the layers of TinyASR's Zipformer2 model (tinyasr_transformers). Each class replaces the
forward of the model layer with the same name; the weights are the model layer's own."""

import torch

from ._ops import ops

NO_ACT, SWOOSH_L = 0, 1


def _linear(x, lin, act=NO_ACT):
    x = x.contiguous()
    out = x.new_empty((x.shape[0], lin.weight.shape[0]))
    ops.linear(out, x, lin.weight, lin.bias, act)
    return out


class ZipformerFeedForward(torch.nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _linear(_linear(x, self.in_proj, SWOOSH_L), self.out_proj)


class ZipformerAttentionWeights(torch.nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = False

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        y = _linear(x, self.in_proj)
        p = _linear(pos_emb, self.linear_pos)
        t = x.shape[0]
        out = x.new_empty((self.heads, t, t))
        ops.attn_weights(out, y, p, self.heads, self.qd, self.pd)
        return out


class ZipformerSelfAttention(torch.nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = False

    def forward(self, x: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        v = _linear(x, self.in_proj)
        o = x.new_empty((x.shape[0], self.heads * self.vd))
        ops.attn_apply(o, attn, v, self.heads, self.vd, self.heads * self.vd, 0)
        return _linear(o, self.out_proj)


class ZipformerNonlinAttention(torch.nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = False

    def forward(self, x: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        hid, t = self.hidden, x.shape[0]
        z = _linear(x, self.in_proj)
        xs = x.new_empty((t, hid))
        ops.nl_gate(xs, z, hid)
        o = x.new_empty((t, hid))
        ops.attn_apply(o, attn[0], xs, 1, hid, hid, 0)
        ops.nl_mul(o, z, hid)
        return _linear(o, self.out_proj)


class ZipformerConvolutionModule(torch.nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, t = self.dim, x.shape[0]
        z = _linear(x, self.in_proj)
        g = x.new_empty((t, d))
        ops.glu(g, z, d)
        dw = self.depthwise_conv
        y = x.new_empty((t, d))
        ops.conv_dw(
            y, g, dw.causal_conv.weight, dw.causal_conv.bias, dw.chunkwise_conv.weight, dw.chunkwise_conv.bias,
            dw.chunkwise_conv_scale, dw.kernel,
        )
        return _linear(y, self.out_proj)


class ZipformerBiasNorm(torch.nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.contiguous().clone()
        ops.bias_norm(out, self.bias, self.log_scale)
        return out
