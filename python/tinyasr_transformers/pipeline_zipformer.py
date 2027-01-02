"""The ASR pipeline with Zipformer2 transducers on its transducer path.

Transformers' ASR pipeline chooses its transducer path from a list of model types; until `zipformer` is in that list
upstream, this subclass adds it. Every other model runs exactly as in the stock pipeline."""

from transformers.pipelines.automatic_speech_recognition import (
    AutomaticSpeechRecognitionPipeline,
)


class ZipformerASRPipeline(AutomaticSpeechRecognitionPipeline):
    def __init__(self, model, *args, **kwargs):
        super().__init__(model, *args, **kwargs)
        self._zipformer = model.config.model_type == "zipformer"
        if self._zipformer:
            self.type = "tdt"
            self._generation_defaults = {}

    def _forward(self, model_inputs, return_timestamps=False, return_language=None, **generate_kwargs):
        if not self._zipformer:
            return super()._forward(model_inputs, return_timestamps, return_language, **generate_kwargs)
        is_last = model_inputs.pop("is_last")
        model_inputs.pop("stride", None)
        model_inputs.pop("num_frames", None)
        out = self.model.generate(  # ty: ignore[not-callable]
            input_features=model_inputs.pop("input_features"),
            attention_mask=model_inputs.pop("attention_mask", None),
            piece_counts=model_inputs.pop("piece_counts", None),
            **generate_kwargs,
        )
        return {"is_last": is_last, "tokens": out.sequences}

    def postprocess(self, model_outputs, decoder_kwargs=None, return_timestamps=None, return_language=None):
        if not self._zipformer:
            return super().postprocess(model_outputs, decoder_kwargs, return_timestamps, return_language)
        if return_timestamps:
            raise ValueError("Timestamps are not available for Zipformer transducers yet.")
        if self.tokenizer is None:
            raise ValueError("The Zipformer pipeline needs the model's tokenizer.")
        pieces = [p for o in model_outputs for seqs in o["tokens"] for p in seqs]
        return {"text": self.tokenizer.format_pieces(pieces)}
