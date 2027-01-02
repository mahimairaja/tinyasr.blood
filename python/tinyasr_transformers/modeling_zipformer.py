"""Zipformer2 RNN-T (TinyASR) in PyTorch.

Full-context (non-streaming) encoder, stateless prediction network and joiner, with TinyASR's beam search. The
module names follow the icefall/TinyASR checkpoints, so their tensors load as they are. Every heavy module has a
plain PyTorch forward and is tagged for Hub kernels, so `kernelize()` can swap in faster implementations.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.integrations import use_kernel_forward_from_hub
from transformers.utils import ModelOutput

from .configuration_zipformer import ZipformerConfig

logger = logging.getLogger(__name__)


def swoosh(x, shift, c):
    """softplus(x - shift) - 0.08 x - c, with softplus written as max(v, 0) + ln(1 + exp(-|v|))."""
    v = x - shift
    return v.clamp(min=0) + torch.log(1 + torch.exp(-v.abs())) - 0.08 * x - c


def swoosh_l(x):
    return swoosh(x, 4.0, 0.035)


def swoosh_r(x):
    return swoosh(x, 1.0, 0.3132617)


@use_kernel_forward_from_hub("ZipformerBiasNorm")
class ZipformerBiasNorm(nn.Module):
    """x * exp(log_scale) / rms(x - bias), per frame."""

    def __init__(self, dim):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(dim))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        ms = ((x - self.bias) ** 2).mean(-1, keepdim=True)
        return x * (torch.exp(self.log_scale) / torch.sqrt(ms))


class ZipformerBypass(nn.Module):
    """orig + (x - orig) * scale, per channel."""

    def __init__(self, dim):
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.ones(dim))

    def forward(self, orig, x):
        return orig + (x - orig) * self.bypass_scale


@use_kernel_forward_from_hub("ZipformerFeedForward")
class ZipformerFeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.out_proj(swoosh_l(self.in_proj(x)))


def rel_pos_encoding(t, dim, device):
    """CompactRelPositionalEncoding of relative positions -(t-1)..t-1: (2t - 1) x dim."""
    v = torch.arange(2 * t - 1, device=device, dtype=torch.float32) - (t - 1)
    cl = math.sqrt(dim)
    xc = cl * torch.sign(v) * (torch.log(v.abs() + cl) - math.log(cl))
    a = torch.atan(xc / (dim / (2.0 * 3.14159265358979)))
    ang = a[:, None] * torch.arange(1, dim // 2 + 1, device=device, dtype=torch.float32)
    pe = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(2 * t - 1, dim)
    pe[:, -1] = 1.0
    return pe


@use_kernel_forward_from_hub("ZipformerAttentionWeights")
class ZipformerAttentionWeights(nn.Module):
    """Attention weights (heads x t x t): content scores plus relative position scores, then softmax."""

    def __init__(self, dim, heads, query_head_dim, pos_head_dim, pos_dim):
        super().__init__()
        self.heads, self.qd, self.pd = heads, query_head_dim, pos_head_dim
        self.in_proj = nn.Linear(dim, 2 * heads * query_head_dim + heads * pos_head_dim)
        self.linear_pos = nn.Linear(pos_dim, heads * pos_head_dim, bias=False)

    def forward(self, x, pos_emb):
        t = x.shape[0]
        h, qd, pd = self.heads, self.qd, self.pd
        y = self.in_proj(x)
        q = y[:, : h * qd].reshape(t, h, qd).transpose(0, 1)
        k = y[:, h * qd : 2 * h * qd].reshape(t, h, qd).transpose(0, 1)
        pq = y[:, 2 * h * qd :].reshape(t, h, pd).transpose(0, 1)
        p = self.linear_pos(pos_emb).reshape(2 * t - 1, h, pd).permute(1, 2, 0)  # h x pd x (2t - 1)
        scores = q @ k.transpose(1, 2)
        pos = pq @ p  # h x t x (2t - 1); query i, key j uses offset t - 1 - i + j
        i = torch.arange(t, device=x.device)
        idx = (t - 1 - i)[:, None] + i[None, :]
        scores = scores + torch.gather(pos, 2, idx.expand(h, t, t))
        return torch.softmax(scores, dim=-1)


@use_kernel_forward_from_hub("ZipformerSelfAttention")
class ZipformerSelfAttention(nn.Module):
    def __init__(self, dim, heads, value_head_dim):
        super().__init__()
        self.heads, self.vd = heads, value_head_dim
        self.in_proj = nn.Linear(dim, heads * value_head_dim)
        self.out_proj = nn.Linear(heads * value_head_dim, dim)

    def forward(self, x, attn):
        t = x.shape[0]
        v = self.in_proj(x).reshape(t, self.heads, self.vd).transpose(0, 1)
        o = (attn @ v).transpose(0, 1).reshape(t, self.heads * self.vd)
        return self.out_proj(o)


@use_kernel_forward_from_hub("ZipformerNonlinAttention")
class ZipformerNonlinAttention(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.hidden = hidden
        self.in_proj = nn.Linear(dim, 3 * hidden)
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x, attn):
        z = self.in_proj(x)
        s, v, g = z.split(self.hidden, dim=-1)
        o = attn[0] @ (v * torch.tanh(s))
        return self.out_proj(o * g)


class ZipformerDepthwiseConv(nn.Module):
    """Causal part (kernel // 2 + 1 taps, left padded) plus the chunkwise part (centred kernel, one chunk of the whole
    sequence) whose output is scaled at both edges."""

    def __init__(self, dim, kernel):
        super().__init__()
        self.kernel = kernel
        self.causal_conv = nn.Conv1d(dim, dim, kernel // 2 + 1, groups=dim)
        self.chunkwise_conv = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, dim, kernel))

    def edge_scale(self, t):
        k = self.kernel
        i = torch.arange(t, device=self.chunkwise_conv_scale.device)
        if t < k:
            has_l = torch.ones(t, dtype=torch.bool, device=i.device)
            has_r = has_l
            li, ri = i, k - t + i
        else:
            has_l, has_r = i < k, i >= t - k
            li = i.clamp(max=k - 1)
            ri = (i - (t - k)).clamp(min=0)
        left = self.chunkwise_conv_scale[0][:, li].T * has_l[:, None]
        right = self.chunkwise_conv_scale[1][:, ri].T * has_r[:, None]
        return 1.0 + left + right  # t x dim

    def forward(self, g):
        t = g.shape[0]
        lp = self.kernel // 2
        x = g.T[None]  # 1 x dim x t
        a = self.causal_conv(F.pad(x, (lp, 0)))[0].T
        b = self.chunkwise_conv(F.pad(x, (lp, lp)))[0].T
        return a + b * self.edge_scale(t)


@use_kernel_forward_from_hub("ZipformerConvolutionModule")
class ZipformerConvolutionModule(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = ZipformerDepthwiseConv(dim, kernel)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        z = self.in_proj(x)
        g = z[:, : self.dim] * torch.sigmoid(z[:, self.dim :])
        return self.out_proj(swoosh_r(self.depthwise_conv(g)))


class ZipformerLayer(nn.Module):
    def __init__(self, config: ZipformerConfig, s: int):
        super().__init__()
        dim, ff, heads = config.encoder_dims[s], config.feedforward_dims[s], config.num_heads[s]
        kernel = config.cnn_module_kernels[s]
        self.self_attn_weights = ZipformerAttentionWeights(
            dim, heads, config.query_head_dims[s], config.pos_head_dims[s], config.pos_dim
        )
        # icefall's three feed-forward sizes: 3/4, 1 and 5/4 of the stack's feedforward_dim
        self.feed_forward1 = ZipformerFeedForward(dim, ff * 3 // 4)
        self.feed_forward2 = ZipformerFeedForward(dim, ff)
        self.feed_forward3 = ZipformerFeedForward(dim, ff * 5 // 4)
        self.nonlin_attention = ZipformerNonlinAttention(dim, 3 * dim // 4)
        self.self_attn1 = ZipformerSelfAttention(dim, heads, config.value_head_dims[s])
        self.self_attn2 = ZipformerSelfAttention(dim, heads, config.value_head_dims[s])
        self.conv_module1 = ZipformerConvolutionModule(dim, kernel)
        self.conv_module2 = ZipformerConvolutionModule(dim, kernel)
        self.norm = ZipformerBiasNorm(dim)
        self.bypass = ZipformerBypass(dim)
        self.bypass_mid = ZipformerBypass(dim)
        # stored in the checkpoints, unused at inference
        self.bypass_scale = nn.Parameter(torch.ones(dim))

    def forward(self, x, pos_emb):
        orig = x
        w = self.self_attn_weights(x, pos_emb)
        x = x + self.feed_forward1(x)
        x = x + self.nonlin_attention(x, w)
        x = x + self.self_attn1(x, w)
        x = x + self.conv_module1(x)
        x = x + self.feed_forward2(x)
        x = self.bypass_mid(orig, x)
        x = x + self.self_attn2(x, w)
        x = x + self.conv_module2(x)
        x = x + self.feed_forward3(x)
        x = self.norm(x)
        return self.bypass(orig, x)


class ZipformerLayers(nn.Module):
    def __init__(self, config, s):
        super().__init__()
        self.pos_dim = config.pos_dim
        self.layers = nn.ModuleList([ZipformerLayer(config, s) for _ in range(config.num_encoder_layers[s])])

    def forward(self, x):
        pe = rel_pos_encoding(x.shape[0], self.pos_dim, x.device)
        for layer in self.layers:
            x = layer(x, pe)
        return x


class ZipformerDownsample(nn.Module):
    """Weighted sum of `factor` consecutive frames (weights softmax(bias)), the last frame repeated as padding."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.bias = nn.Parameter(torch.zeros(factor))

    def forward(self, x):
        t, d = x.shape
        ds = self.factor
        dt = (t + ds - 1) // ds
        pad = dt * ds - t
        if pad:
            x = torch.cat([x, x[-1:].expand(pad, d)])
        w = torch.softmax(self.bias, dim=0)
        return (x.reshape(dt, ds, d) * w[None, :, None]).sum(1)


class ZipformerDownsampledStack(nn.Module):
    """A stack run at a lower frame rate: downsample, layers, repeat each frame back, bypass with the input."""

    def __init__(self, config, s):
        super().__init__()
        self.factor = config.downsampling_factors[s]
        self.downsample = ZipformerDownsample(self.factor)
        self.encoder = ZipformerLayers(config, s)
        self.out_combiner = ZipformerBypass(config.encoder_dims[s])

    def forward(self, x):
        t = x.shape[0]
        y = self.encoder(self.downsample(x))
        y = y.repeat_interleave(self.factor, dim=0)[:t]
        return self.out_combiner(x, y)


@use_kernel_forward_from_hub("ZipformerConvNeXt")
class ZipformerConvNeXt(nn.Module):
    def __init__(self, channels=128, hidden=384):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.pointwise_conv1 = nn.Conv2d(channels, hidden, 1)
        self.pointwise_conv2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        return x + self.pointwise_conv2(swoosh_l(self.pointwise_conv1(self.depthwise_conv(x))))


@use_kernel_forward_from_hub("ZipformerSubsampling")
class ZipformerSubsampling(nn.Module):
    """Front end: three 3x3 convolutions (swoosh_r), ConvNeXt, linear and BiasNorm; 100 Hz fbank to 50 Hz frames."""

    def __init__(self, config: ZipformerConfig):
        super().__init__()
        self.conv = nn.ModuleDict(
            {
                "0": nn.Conv2d(1, 8, 3, padding=(0, 1)),
                "4": nn.Conv2d(8, 32, 3, stride=2),
                "7": nn.Conv2d(32, 128, 3, stride=(1, 2)),
            }
        )
        self.convnext = ZipformerConvNeXt()
        freq = ((config.num_mel_bins - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(128 * freq, config.encoder_dims[0])
        self.out_norm = ZipformerBiasNorm(config.encoder_dims[0])

    def forward(self, feats):
        x = feats[None, None]  # 1 x 1 x t x 80
        x = swoosh_r(self.conv["0"](x))
        x = swoosh_r(self.conv["4"](x))
        x = swoosh_r(self.conv["7"](x))
        x = self.convnext(x)  # 1 x 128 x t' x 19
        x = x[0].permute(1, 0, 2).reshape(x.shape[2], -1)  # t' x (128 * 19), channel major
        return self.out_norm(self.out(x))


class ZipformerEncoderStacks(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dims = config.encoder_dims
        self.encoders = nn.ModuleList(
            [
                ZipformerLayers(config, s)
                if config.downsampling_factors[s] == 1
                else ZipformerDownsampledStack(config, s)
                for s in range(len(config.encoder_dims))
            ]
        )
        self.downsample_output = ZipformerDownsample(2)

    def forward(self, x):
        outs = []
        for s, stack in enumerate(self.encoders):
            d, cd = self.dims[s], x.shape[1]
            if d < cd:
                x = x[:, :d]
            elif d > cd:
                x = F.pad(x, (0, d - cd))
            x = stack(x)
            outs.append(x)
        # full width: the last stack, then the extra channels of earlier, wider stacks
        parts, od = [outs[-1]], self.dims[-1]
        for s in range(len(outs) - 2, -1, -1):
            if self.dims[s] > od:
                parts.append(outs[s][:, od : self.dims[s]])
                od = self.dims[s]
        return self.downsample_output(torch.cat(parts, dim=1))


class ZipformerPreTrainedModel(PreTrainedModel):
    config_class = ZipformerConfig
    base_model_prefix = "zipformer"
    main_input_name = "input_features"
    _no_split_modules = ["ZipformerLayer"]  # noqa: RUF012 (Transformers declares it a list)

    def _init_weights(self, module):
        pass


class ZipformerEncoder(nn.Module):
    """fbank frames (t x 80, 100 Hz) to encoder frames (25 Hz x 512)."""

    def __init__(self, config):
        super().__init__()
        self.encoder_embed = ZipformerSubsampling(config)
        self.encoder = ZipformerEncoderStacks(config)


@use_kernel_forward_from_hub("ZipformerRNNTDecoder")
class ZipformerRNNTDecoder(nn.Module):
    """Stateless prediction network: embedding, grouped causal conv over the last `context_size` tokens, ReLU."""

    def __init__(self, config):
        super().__init__()
        d = config.decoder_dim
        self.embedding = nn.Embedding(config.vocab_size, d)
        self.conv = nn.Conv1d(d, d, config.context_size, groups=d // 4, bias=False)

    def forward(self, context):  # context: n x context_size token ids
        e = self.embedding(context).transpose(1, 2)  # n x d x context
        return torch.relu(self.conv(e)[:, :, 0])


class ZipformerRNNTJoiner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_proj = nn.Linear(512, config.joiner_dim)
        self.decoder_proj = nn.Linear(config.decoder_dim, config.joiner_dim)
        self.output_linear = nn.Linear(config.joiner_dim, config.vocab_size)


@dataclass
class ZipformerRNNTOutput(ModelOutput):
    """Encoder output of one piece of audio."""

    last_hidden_state: torch.Tensor | None = None


@dataclass
class ZipformerGenerateOutput(ModelOutput):
    """Token ids of the best hypothesis of each piece, and the pieces of each input."""

    sequences: list | None = None


class ZipformerForRNNT(ZipformerPreTrainedModel):
    def __init__(self, config: ZipformerConfig):
        super().__init__(config)
        enc = ZipformerEncoder(config)
        # the checkpoints keep the front end and the stacks at the top level
        self.encoder_embed = enc.encoder_embed
        self.encoder = enc.encoder
        self.lang_embed = nn.Embedding(config.num_language_embeddings, config.encoder_dims[0])
        self.decoder = ZipformerRNNTDecoder(config)
        self.joiner = ZipformerRNNTJoiner(config)
        self.post_init()

    def language_ids(self, language: int | str) -> tuple[torch.Tensor, int]:
        """The token ids a language may emit, as tinyasr builds them: the shared block (blank first) and the first
        language's block (English), then the language's own block. A config with `first_block_all=False` keeps the
        first language's block for that language only."""
        c = self.config
        li = c.languages.index(language) if isinstance(language, str) else int(language)
        if not 0 <= li < len(c.languages):
            raise ValueError(f"language {language!r} out of range (the model has {len(c.languages)}: {c.languages})")
        shared, size = c.shared_vocab_size, c.language_vocab_size
        first = shared + size if getattr(c, "first_block_all", True) or li == 0 else shared
        ids = list(range(first))
        if li != 0:
            ids += range(shared + li * size, shared + (li + 1) * size)
        return torch.tensor(ids), li

    def encode(self, feats: torch.Tensor, language: int | str = 0) -> torch.Tensor:
        """One piece's fbank frames (t x 80) to encoder frames (t' x 512)."""
        _, li = self.language_ids(language)
        x = self.encoder_embed(feats)
        x = x + self.lang_embed.weight[li]
        return self.encoder(x)

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        language: int | str = 0,
        **kwargs: Any,
    ) -> ZipformerRNNTOutput:
        """input_features: batch x t x 80. Returns the encoder output of the first item."""
        feats = input_features[0]
        if attention_mask is not None:
            feats = feats[: int(attention_mask[0].sum())]
        return ZipformerRNNTOutput(last_hidden_state=self.encode(feats, language))

    @torch.no_grad()
    def _search_weights(self, language):
        """CPU copies of the joiner and prediction network for one language: the search runs many tiny steps, which
        are faster on the CPU than as GPU launches."""
        cache = self.__dict__.setdefault("_search_cache", {})
        key = (language, self.joiner.output_linear.weight.data_ptr())
        if key not in cache:
            ids, _ = self.language_ids(language)
            j = self.joiner
            cache[key] = {
                "ids": ids.tolist(),
                "w_out": j.output_linear.weight[ids.to(j.output_linear.weight.device)]
                .detach()
                .float()
                .cpu()
                .contiguous(),
                "b_out": j.output_linear.bias[ids.to(j.output_linear.bias.device)].detach().float().cpu(),
                "emb": self.decoder.embedding.weight.detach().float().cpu(),
                "conv": self.decoder.conv.weight.detach().float().cpu(),
                "dp_w": j.decoder_proj.weight.detach().float().cpu(),
                "dp_b": j.decoder_proj.bias.detach().float().cpu(),
                "dp": {},
            }
        return cache[key]

    def _project_contexts(self, w, ctxs):
        """Projected prediction-network outputs for token contexts (tuples), cached per context."""
        todo = [c for c in dict.fromkeys(ctxs) if c not in w["dp"]]
        if todo:
            d = w["emb"].shape[1]
            e = w["emb"][torch.tensor(todo)].transpose(1, 2)  # n x d x context
            y = torch.relu(F.conv1d(e, w["conv"], groups=d // 4)[:, :, 0])
            for c, row in zip(todo, F.linear(y, w["dp_w"], w["dp_b"])):
                w["dp"][c] = row
        return [w["dp"][c] for c in ctxs]

    @torch.no_grad()
    def beam_search(self, enc: torch.Tensor, language: int | str = 0, num_beams: int = 4) -> list[int]:
        """TinyASR's RNN-T beam search over one piece's encoder frames: one symbol a frame, the best `num_beams`
        candidates kept (ties by candidate order), equal token sequences merged by adding their probabilities."""
        w = self._search_weights(language)
        ids, w_out_t, b_out = w["ids"], w["w_out"].T, w["b_out"]
        nv, blank = len(ids), self.config.blank_id
        ep = self.joiner.encoder_proj(enc).float().cpu()
        hyps = [((), 0.0, (0,) * self.config.context_size)]
        dps = torch.stack(self._project_contexts(w, [hyps[0][2]]))
        for i in range(ep.shape[0]):
            logp = torch.log_softmax(torch.addmm(b_out, torch.tanh(ep[i] + dps), w_out_t), dim=-1)
            flat = (logp + torch.tensor([lp for _, lp, _ in hyps])[:, None]).reshape(-1)
            k = min(num_beams, flat.numel())
            vals, idx = torch.topk(flat, k)
            if int((flat == vals[-1]).sum()) != int((vals == vals[-1]).sum()):
                # a tie at the cut: take the lowest candidate indices, as the reference does
                idx = torch.sort(flat, descending=True, stable=True).indices[:k]
                vals = flat[idx]
            order = sorted(zip(vals.tolist(), idx.tolist()), key=lambda t: (-t[0], t[1]))
            nxt, src = [], []
            for s, c in order:
                hi, kk = divmod(c, nv)
                tok = ids[kk]
                toks, _, ctx = hyps[hi]
                if tok != blank:
                    toks = toks + (tok,)
                    ctx = ctx[1:] + (tok,)
                found = next((q for q, (t2, _, _) in enumerate(nxt) if t2 == toks), None)
                if found is not None:
                    t2, lp, c2 = nxt[found]
                    hi_, lo_ = max(lp, s), min(lp, s)
                    nxt[found] = (t2, hi_ + math.log(1.0 + math.exp(lo_ - hi_)), c2)
                else:
                    nxt.append((toks, s, ctx))
                    src.append(hi)
            dps = torch.stack(self._project_contexts(w, [c for _, _, c in nxt]))
            hyps = nxt
        best = 0
        for q in range(1, len(hyps)):
            if hyps[q][1] >= hyps[best][1]:
                best = q
        return list(hyps[best][0])

    @torch.no_grad()
    def greedy_search(self, enc: torch.Tensor, language: int | str = 0, max_symbols: int = 3) -> list[int]:
        ids, _ = self.language_ids(language)
        ids = ids.to(enc.device)
        j = self.joiner
        w_out, b_out = j.output_linear.weight[ids], j.output_linear.bias[ids]
        ctx = [0] * self.config.context_size
        dp = j.decoder_proj(self.decoder(torch.tensor([ctx], device=enc.device)))[0]
        toks = []
        for e in j.encoder_proj(enc):
            for _ in range(max_symbols):
                k = int(torch.argmax(torch.tanh(e + dp) @ w_out.T + b_out))
                tok = int(ids[k])
                if tok == self.config.blank_id:
                    break
                toks.append(tok)
                ctx = ctx[1:] + [tok]
                dp = j.decoder_proj(self.decoder(torch.tensor([ctx], device=enc.device)))[0]
        return toks

    def _kernelize_for_device(self):
        """Hub kernels are chosen for the device the model is on when it is kernelized. A model loaded on the CPU and
        moved to the GPU afterwards (as pipelines do without `accelerate`) is kernelized again for its new device. With
        `metal_kernels=True` on MPS, the prebuilt Metal kernels are fetched first (see `fetch_metal_kernels`)."""
        if not getattr(self, "use_kernels", False) or getattr(self, "_kernels_for", None) == self.device.type:
            return
        self._kernels_for = self.device.type
        if self.device.type == "cpu":
            return
        if self.device.type == "mps" and getattr(self.config, "metal_kernels", False):
            fetch_metal_kernels()
        self.set_use_kernels(True)

    @torch.no_grad()
    def generate(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        language: int | str = 0,
        num_beams: int | None = None,
        **kwargs: Any,
    ) -> ZipformerGenerateOutput:
        """Token ids for each input. Each input is given as its pieces (`input_features`: pieces x t x 80, with
        `attention_mask` marking the frames of each piece, and `piece_counts` saying how many pieces each input has,
        as the processor returns them). Returns a list (one entry per input) of lists of token-id lists (one per
        piece)."""
        num_beams = num_beams or self.config.beam_width
        self._kernelize_for_device()
        counts = kwargs.get("piece_counts")
        if counts is None:
            counts = [input_features.shape[0]]
        counts = [int(c) for c in counts]
        per_piece = []
        for p in range(input_features.shape[0]):
            feats = input_features[p]
            if attention_mask is not None:
                feats = feats[: int(attention_mask[p].sum())]
            enc = self.encode(feats.to(self.device, torch.float32), language)
            if num_beams > 1:
                per_piece.append(self.beam_search(enc, language, num_beams))
            else:
                per_piece.append(self.greedy_search(enc, language))
        out, i = [], 0
        for c in counts:
            out.append(per_piece[i : i + c])
            i += c
        return ZipformerGenerateOutput(sequences=out)


# Hub kernels. Kept in this file so the remote-code copy on the Hub gets them too.
class _NoZipformerKernelNotices(logging.Filter):
    """Our layers are tagged for Hub kernels that are not published yet; drop only those layers' notices."""

    def filter(self, record):
        return "for layer `Zipformer" not in record.getMessage()


# Metal kernels for the Apple GPU, from a local build of the kernel repo when TINYASR_KERNELS points at it. (The Hub
# repo KERNEL_REPO is not published yet; once it is, it becomes the default.)
KERNEL_REPO = "mahimairaja/tinyasr-zipformer"
KERNEL_LAYERS = (
    "ZipformerFeedForward",
    "ZipformerAttentionWeights",
    "ZipformerSelfAttention",
    "ZipformerNonlinAttention",
    "ZipformerConvolutionModule",
    "ZipformerBiasNorm",
)


# Prebuilt Metal kernels, one build per PyTorch version, until the Hub kernel repo is approved.
KERNEL_FILES_REPO = "mahimairaja/tinyasr.blood"
# The Hub commit that holds kernels/: a fixed commit, so a later push to the repo cannot change the code loaded.
KERNEL_FILES_REVISION = "bcdcf77de15bdc888741d90eda0e949b81a732c6"
KERNEL_RELEASE = "https://github.com/mahimairaja/tinyasr.blood/releases/download/kernels-v1/"
# SHA-256 of each release archive (the release's SHA256SUMS): an archive that does not match is not unpacked.
KERNEL_RELEASE_SHA256 = {
    "torch210": "c9f3ca6ee09087046b23f68f65467c3a1dd47d16f238a97c6c6550d908f59ea3",
    "torch211": "1d47c9aa16fffe64cd4ead114d276b47ad1550a4ef4774318c41701fc28def11",
    "torch212": "b3c3c9ec1b58374bcc3b33aa3728b5726d04923cbbdd186a4822413ce8ceb081",
    "torch213": "0ce696b6d3273a1d16310ca7ddfc128f7c9eccc6ff3ea5699f4ceba8e4d2194a",
    "torch214": "1fbcbbc022f4fba432fe2fc608bc1320679d3d42498ca94045bfca862f6796c0",
    "torch215": "f3d92b7d5cb4fd76faca72269c7722ed413d8a6947c2e2c54e8e17c324bcb9da",
    "torch216": "a3115f94996ff805d4f9767f11068bfc80bd3e7e69085242d745108c33d0b848",
}
_kernels_registered = False


def _register(path):
    from pathlib import Path

    from kernels import LocalLayerRepository, register_kernel_mapping

    global _kernels_registered
    register_kernel_mapping(
        {name: {"mps": LocalLayerRepository(Path(path), layer_name=name)} for name in KERNEL_LAYERS}
    )
    _kernels_registered = True


def _register_kernels():
    """A local build of kernels/ (`nix run .#build-and-copy`), when TINYASR_KERNELS points at its build folder."""
    import os

    local = os.environ.get("TINYASR_KERNELS")
    if local:
        _register(local)


def fetch_metal_kernels() -> None:
    """Downloads the prebuilt Metal kernels matching this PyTorch (from the Hugging Face repo, else the GitHub release)
    and maps the model's layers to them. Does nothing when kernels are mapped already (TINYASR_KERNELS)."""
    if _kernels_registered:
        return
    import hashlib
    import tarfile
    import urllib.request
    from pathlib import Path

    major, minor = torch.__version__.split(".")[:2]
    variant = f"torch{major}{minor}-metal-aarch64-darwin"
    try:
        from huggingface_hub import snapshot_download

        root = (
            Path(
                snapshot_download(
                    KERNEL_FILES_REPO, revision=KERNEL_FILES_REVISION, allow_patterns=[f"kernels/{variant}/*"]
                )
            )
            / "kernels"
        )
        if not (root / variant).is_dir():
            raise FileNotFoundError(variant)
    except OSError:  # FileNotFoundError, offline, the Hub's HTTP errors
        from huggingface_hub.constants import HF_HOME

        root = Path(HF_HOME) / "tinyasr-kernels-v1"
        if not (root / variant).is_dir():
            root.mkdir(parents=True, exist_ok=True)
            archive = root / f"{variant}.tar.gz"
            try:
                urllib.request.urlretrieve(f"{KERNEL_RELEASE}tinyasr-zipformer-{variant}.tar.gz", archive)
            except OSError:  # URLError, HTTPError
                logger.warning("No prebuilt Metal kernels for PyTorch %s.%s; using plain PyTorch.", major, minor)
                return
            want = KERNEL_RELEASE_SHA256.get(f"torch{major}{minor}")
            got = hashlib.sha256(archive.read_bytes()).hexdigest()
            if got != want:
                archive.unlink()
                logger.warning(
                    "The Metal kernel archive for PyTorch %s.%s failed its checksum; using plain PyTorch.", major, minor
                )
                return
            with tarfile.open(archive) as tar:
                tar.extractall(root, filter="data")
            archive.unlink()
    _register(root)


try:
    _register_kernels()
except ImportError:
    pass

for _name in ("kernels", "kernels._internals.layer.layer"):
    logging.getLogger(_name).addFilter(_NoZipformerKernelNotices())
