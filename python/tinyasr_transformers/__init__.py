"""TinyASR's Zipformer2 transducer for Hugging Face Transformers.

Importing this package registers the model with the Auto classes (AutoConfig, AutoModelForRNNT,
AutoFeatureExtractor, AutoTokenizer, AutoProcessor) and puts it on the ASR pipeline's transducer path."""

from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForRNNT,
    AutoProcessor,
    AutoTokenizer,
)
from transformers.pipelines import PIPELINE_REGISTRY

from .configuration_zipformer import ZipformerConfig
from .feature_extraction_zipformer import ZipformerFeatureExtractor
from .modeling_zipformer import KERNEL_LAYERS, KERNEL_REPO, ZipformerForRNNT
from .pipeline_zipformer import ZipformerASRPipeline
from .processing_zipformer import ZipformerProcessor
from .tokenization_zipformer import ZipformerTokenizer

AutoConfig.register("zipformer", ZipformerConfig)
AutoModelForRNNT.register(ZipformerConfig, ZipformerForRNNT)
AutoFeatureExtractor.register(ZipformerConfig, ZipformerFeatureExtractor)
AutoTokenizer.register(ZipformerConfig, slow_tokenizer_class=ZipformerTokenizer)
AutoProcessor.register(ZipformerConfig, ZipformerProcessor)
PIPELINE_REGISTRY.register_pipeline(
    "automatic-speech-recognition", pipeline_class=ZipformerASRPipeline, pt_model=AutoModelForRNNT, type="multimodal"
)

__all__ = [
    "KERNEL_LAYERS",
    "KERNEL_REPO",
    "ZipformerASRPipeline",
    "ZipformerConfig",
    "ZipformerFeatureExtractor",
    "ZipformerForRNNT",
    "ZipformerProcessor",
    "ZipformerTokenizer",
]
