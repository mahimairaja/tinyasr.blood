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
import logging

from .configuration_zipformer import ZipformerConfig
from .feature_extraction_zipformer import ZipformerFeatureExtractor
from .modeling_zipformer import ZipformerForRNNT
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


def _register_kernels():
    import os
    from pathlib import Path

    from kernels import LayerRepository, LocalLayerRepository, register_kernel_mapping

    local = os.environ.get("TINYASR_KERNELS")
    if not local:
        return

    def repo(name):
        if local:
            return LocalLayerRepository(Path(local), layer_name=name)
        return LayerRepository(repo_id=KERNEL_REPO, layer_name=name, version=1)

    register_kernel_mapping({name: {"mps": repo(name)} for name in KERNEL_LAYERS})


try:
    _register_kernels()
except ImportError:
    pass

for _name in ("kernels", "kernels._internals.layer.layer"):
    logging.getLogger(_name).addFilter(_NoZipformerKernelNotices())

__all__ = [
    "ZipformerConfig",
    "ZipformerFeatureExtractor",
    "ZipformerForRNNT",
    "ZipformerASRPipeline",
    "ZipformerProcessor",
    "ZipformerTokenizer",
]
