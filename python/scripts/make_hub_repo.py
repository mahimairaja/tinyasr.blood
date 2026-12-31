"""Assembles the Transformers files of the Hugging Face repo mahimairaja/tinyasr.blood.

    python scripts/make_hub_repo.py HF_DIR OLD_CONFIG OUT_DIR

HF_DIR is the folder scripts/make_hf_model.py writes (config, weights, processor and tokenizer files). OLD_CONFIG is the
repo's current config.json: its keys (name, model, vad, tool, ...) are kept, since the Mac app fetches that file. OUT_DIR
gets the files to upload: the configs with auto_map entries, the weights, and the model code, so that

    pipeline("automatic-speech-recognition", model="mahimairaja/tinyasr.blood", trust_remote_code=True)

works without installing this package.
"""

import json
import shutil
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "tinyasr_transformers"
CODE = [
    "configuration_zipformer.py",
    "modeling_zipformer.py",
    "feature_extraction_zipformer.py",
    "tokenization_zipformer.py",
    "processing_zipformer.py",
    "pipeline_zipformer.py",
]


def main(hf_dir, old_config, out):
    hf_dir, out = Path(hf_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ["model.safetensors", "tokens.json"]:
        shutil.copyfile(hf_dir / name, out / name)
    for name in CODE:
        shutil.copyfile(PKG / name, out / name)

    config = json.loads(Path(old_config).read_text())
    config.update(json.loads((hf_dir / "config.json").read_text()))
    config["auto_map"] = {
        "AutoConfig": "configuration_zipformer.ZipformerConfig",
        "AutoModelForRNNT": "modeling_zipformer.ZipformerForRNNT",
    }
    config["custom_pipelines"] = {
        "automatic-speech-recognition": {
            "impl": "pipeline_zipformer.ZipformerASRPipeline",
            "pt": ["AutoModelForRNNT"],
            "type": "multimodal",
        }
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    processor = json.loads((hf_dir / "processor_config.json").read_text())
    for key in ["_window", "_banks"]:
        processor["feature_extractor"].pop(key, None)
    processor["auto_map"] = {"AutoProcessor": "processing_zipformer.ZipformerProcessor"}
    processor["feature_extractor"]["auto_map"] = {
        "AutoFeatureExtractor": "feature_extraction_zipformer.ZipformerFeatureExtractor",
        "AutoProcessor": "processing_zipformer.ZipformerProcessor",
    }
    (out / "processor_config.json").write_text(json.dumps(processor, indent=2) + "\n")

    tokenizer = json.loads((hf_dir / "tokenizer_config.json").read_text())
    tokenizer["auto_map"] = {
        "AutoTokenizer": ["tokenization_zipformer.ZipformerTokenizer", None],
        "AutoProcessor": "processing_zipformer.ZipformerProcessor",
    }
    (out / "tokenizer_config.json").write_text(json.dumps(tokenizer, indent=2) + "\n")
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
