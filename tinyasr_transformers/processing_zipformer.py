"""Processor of the Zipformer2 transducer (TinyASR): feature extractor plus tokenizer."""

from transformers import ProcessorMixin


class ZipformerProcessor(ProcessorMixin):
    """Audio in (`__call__` runs the feature extractor), text out (`batch_decode` formats each input as TinyASR does,
    one line per 20 s piece)."""

    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "ZipformerFeatureExtractor"
    tokenizer_class = "ZipformerTokenizer"

    def __init__(self, feature_extractor, tokenizer, **kwargs):
        super().__init__(feature_extractor, tokenizer, **kwargs)

    def __call__(self, audio=None, sampling_rate=None, return_tensors="pt", **kwargs):
        return self.feature_extractor(audio, sampling_rate=sampling_rate, return_tensors=return_tensors, **kwargs)

    def batch_decode(self, sequences, **kwargs):
        """Text of each input. `sequences` is the output of `generate` (or its `sequences`): per input, the token ids
        of each of its pieces."""
        if hasattr(sequences, "sequences"):
            sequences = sequences.sequences
        return [self.tokenizer.format_pieces(pieces) for pieces in sequences]

    def decode(self, sequences, **kwargs):
        return self.batch_decode([sequences] if sequences and isinstance(sequences[0][0], int) else sequences)[0]
