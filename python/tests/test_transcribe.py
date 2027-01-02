"""A known clip through pipeline() gives the text the Blood engine and TinyASR give for it."""

import wave
from pathlib import Path

import numpy as np
import pytest
from transformers import pipeline

from tinyasr_transformers import ZipformerForRNNT, ZipformerProcessor

REPO = "mahimairaja/tinyasr.blood"
REVISION = "bcdcf77de15bdc888741d90eda0e949b81a732c6"
CLIP = Path(__file__).parent / "data" / "librispeech-1272-128104-0001.wav"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def asr():
    try:
        model = ZipformerForRNNT.from_pretrained(REPO, revision=REVISION)
        processor = ZipformerProcessor.from_pretrained(REPO, revision=REVISION)
    except OSError as e:
        pytest.skip(f"the weights are not available: {e}")
    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device="cpu",
    )


def test_known_clip(asr):
    out = asr({"raw": read_wav(CLIP), "sampling_rate": 16000})
    assert out["text"] == "Nor is Mr. Quilter's manner less interesting than his matter."


def test_language_code_and_index_agree(asr):
    # the pipeline takes the keys out of its input dict, so each call gets its own
    by_code = asr({"raw": read_wav(CLIP), "sampling_rate": 16000}, generate_kwargs={"language": "en"})
    by_index = asr({"raw": read_wav(CLIP), "sampling_rate": 16000}, generate_kwargs={"language": 0})
    assert by_code["text"] == by_index["text"]
