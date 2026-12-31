"""Builds a Transformers model folder (config, weights, tokenizer, feature extractor, processor) from the output of
tzf_to_safetensors.py.

    python scripts/make_hf_model.py work/tzf work/hf/tinyasr-en-es-it-pt
"""

import json
import os
import sys

from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyasr_transformers import (  # noqa: E402
    ZipformerConfig,
    ZipformerFeatureExtractor,
    ZipformerForRNNT,
    ZipformerProcessor,
    ZipformerTokenizer,
)


def main(src, out):
    s = json.load(open(os.path.join(src, "tzf_config.json")))["settings"]
    n = int(s["n_stacks"])
    per = lambda k: [int(s[f"{k}.{i}"]) for i in range(n)]  # noqa: E731
    cfg = ZipformerConfig(
        encoder_dims=per("encoder_dim"),
        num_encoder_layers=per("num_encoder_layers"),
        downsampling_factors=per("downsampling_factor"),
        feedforward_dims=per("feedforward_dim"),
        num_heads=per("num_heads"),
        query_head_dims=per("query_head_dim"),
        value_head_dims=per("value_head_dim"),
        pos_head_dims=per("pos_head_dim"),
        cnn_module_kernels=per("cnn_module_kernel"),
        pos_dim=int(s["pos_dim"]),
        shared_vocab_size=int(s["shared"]),
        language_vocab_size=int(s["lang_size"]),
    )
    model = ZipformerForRNNT(cfg)
    sd = load_file(os.path.join(src, "model.safetensors"))
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("eou_head")}, strict=True)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tok = ZipformerTokenizer(os.path.join(src, "pieces.json"))
    ZipformerProcessor(ZipformerFeatureExtractor(), tok).save_pretrained(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
