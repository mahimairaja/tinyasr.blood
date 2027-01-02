"""Configuration of the Zipformer2 transducer (TinyASR)."""

from collections.abc import Sequence

from transformers import PretrainedConfig


class ZipformerConfig(PretrainedConfig):
    """Configuration of [`ZipformerForRNNT`]: a Zipformer2 encoder (6 stacks at different frame rates and widths) with
    a stateless RNN-T prediction network and joiner, as in TinyASR.

    Args:
        encoder_dims, num_encoder_layers, downsampling_factors, feedforward_dims, num_heads, query_head_dims,
        value_head_dims, pos_head_dims, cnn_module_kernels: one value per stack.
        pos_dim: width of the relative positional encodings.
        vocab_size: rows of the decoder embedding and the joiner's output layer (all languages).
        shared_vocab_size: tokens every language may emit (blank first).
        language_vocab_size: tokens of each language after the shared ones.
        languages: language codes, in the order of their token blocks and language embeddings.
        decoder_dim, joiner_dim, context_size: prediction network and joiner sizes.
        blank_id: the blank token.
        beam_width: beam width of `generate` (1: greedy).
        metal_kernels: on MPS, download and use the engine's prebuilt Metal kernels.
        chunk_samples: audio is encoded in pieces of this many samples (20 s at 16 kHz), as TinyASR does.
    """

    model_type = "zipformer"

    def __init__(
        self,
        encoder_dims: Sequence[int] = (192, 256, 384, 512, 384, 256),
        num_encoder_layers: Sequence[int] = (2, 2, 3, 3, 3, 2),
        downsampling_factors: Sequence[int] = (1, 2, 4, 8, 4, 2),
        feedforward_dims: Sequence[int] = (512, 768, 1024, 1536, 1024, 768),
        num_heads: Sequence[int] = (4, 4, 4, 8, 4, 4),
        query_head_dims: Sequence[int] = (32,) * 6,
        value_head_dims: Sequence[int] = (12,) * 6,
        pos_head_dims: Sequence[int] = (4,) * 6,
        cnn_module_kernels: Sequence[int] = (31, 31, 15, 15, 15, 31),
        pos_dim: int = 48,
        num_mel_bins: int = 80,
        vocab_size: int = 4128,
        shared_vocab_size: int = 32,
        language_vocab_size: int = 1024,
        languages: Sequence[str] = ("en", "es", "it", "pt"),
        num_language_embeddings: int = 16,
        decoder_dim: int = 512,
        joiner_dim: int = 512,
        context_size: int = 2,
        blank_id: int = 0,
        eou_id: int = 12,
        beam_width: int = 4,
        metal_kernels: bool = False,
        chunk_samples: int = 320000,
        min_chunk_frames: int = 16,
        **kwargs,
    ) -> None:
        self.encoder_dims = list(encoder_dims)
        self.num_encoder_layers = list(num_encoder_layers)
        self.downsampling_factors = list(downsampling_factors)
        self.feedforward_dims = list(feedforward_dims)
        self.num_heads = list(num_heads)
        self.query_head_dims = list(query_head_dims)
        self.value_head_dims = list(value_head_dims)
        self.pos_head_dims = list(pos_head_dims)
        self.cnn_module_kernels = list(cnn_module_kernels)
        self.pos_dim = pos_dim
        self.num_mel_bins = num_mel_bins
        self.vocab_size = vocab_size
        self.shared_vocab_size = shared_vocab_size
        self.language_vocab_size = language_vocab_size
        self.languages = list(languages)
        self.num_language_embeddings = num_language_embeddings
        self.decoder_dim = decoder_dim
        self.joiner_dim = joiner_dim
        self.context_size = context_size
        self.blank_id = blank_id
        self.eou_id = eou_id
        self.beam_width = beam_width
        self.metal_kernels = metal_kernels
        self.chunk_samples = chunk_samples
        self.min_chunk_frames = min_chunk_frames
        kwargs.setdefault("pad_token_id", blank_id)
        super().__init__(**kwargs)
