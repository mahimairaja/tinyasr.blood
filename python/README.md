# TinyASR in Hugging Face Transformers

A proof of concept that runs [TinyASR](https://github.com/TelegramMessenger/TinyASR)'s Zipformer2 transducer
(English, Spanish, Italian, Portuguese) through the standard Transformers APIs: `pipeline()`, `AutoModelForRNNT`,
`AutoProcessor` and `generate()`.

It is a PyTorch port of the reference encoder, filterbank, beam search and text formatting from
[tinyasr.blood](..). Everything is checked against that engine:

| Check | Result |
|---|---|
| Encoder output on a 60 s clip vs the Blood reference | max difference 3e-6 |
| Transcripts on 103 clips (30 TTS, 73 LibriSpeech) vs Blood f32 | 103 of 103 identical, word for word |
| `pipeline()` on CPU and on the Apple GPU (MPS) | 103 of 103 identical |
| WER / CER (jiwer) on the 103 clips | 10.03% / 5.13%, same as Blood |
| `pipeline()` on MPS with the Metal kernels | 103 of 103 identical |

The goal is to upstream the model into Transformers. Until that lands, install it from this repository.

## Install

```bash
pip install "git+https://github.com/mahimairaja/tinyasr.blood#subdirectory=python"
```

For development, from this folder, with [uv](https://docs.astral.sh/uv/) (the versions are pinned in `uv.lock`):

```bash
uv sync                          # the environment, with ruff, ty and pytest
uv run pytest                    # a known clip through pipeline() (downloads the weights once)
uv run ruff check . && uv run ruff format --check . && uv run ty check
```

## Get the weights

The model loads the weights TinyASR ships (its `.tzf` file, dequantized), so the output matches the TinyASR apps
exactly:

```bash
python scripts/tzf_to_safetensors.py "$HOME/Library/Application Support/TinyASR/en-es-it-pt.tzf" work/tzf
python scripts/make_hf_model.py work/tzf work/hf/tinyasr-en-es-it-pt
```

## Use it from Python

Import `tinyasr_transformers` once; it registers the model with the Auto classes and the ASR pipeline.

### pipeline

```python
import tinyasr_transformers  # registers the model
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="work/hf/tinyasr-en-es-it-pt")
print(asr("meeting.wav")["text"])  # any format ffmpeg reads
print(asr({"raw": samples, "sampling_rate": 16000})["text"])  # float32 samples, 16 kHz mono
```

Use `device="mps"` for the Apple GPU or `device="cuda"` for an NVIDIA GPU.

### AutoModelForRNNT + AutoProcessor

```python
import tinyasr_transformers  # registers the model
from transformers import AutoModelForRNNT, AutoProcessor

processor = AutoProcessor.from_pretrained("work/hf/tinyasr-en-es-it-pt")
model = AutoModelForRNNT.from_pretrained("work/hf/tinyasr-en-es-it-pt")

inputs = processor(samples, sampling_rate=16000)  # 16 kHz mono float32
out = model.generate(**inputs)  # beam search, width 4
print(processor.batch_decode(out)[0])
```

Options of `generate`: `language` (`"en"`, `"es"`, `"it"` or `"pt"`; default `"en"`) and `num_beams` (1 for
greedy decoding).

## How it works

- `ZipformerFeatureExtractor`: TinyASR's Kaldi log-mel filterbank (80 bins, 25 ms window every 10 ms). Long audio
  is cut into 20 s pieces, each encoded on its own, as TinyASR does.
- `ZipformerForRNNT`: the Zipformer2 encoder (6 stacks at 50, 25, 12.5, 6.25, 12.5 and 25 Hz), the stateless
  prediction network and the joiner. Module names follow the TinyASR checkpoints, so the tensors load as they are.
- `generate`: TinyASR's beam search (one symbol a frame, the best 4 hypotheses kept, equal token sequences merged).
- `ZipformerProcessor.batch_decode`: TinyASR's text rules (capital after a sentence end, balanced quotes, a full
  stop at the end).
- The heavy layers (attention, feed-forward, convolution, BiasNorm) are tagged with `@use_kernel_forward_from_hub`. On the
  Apple GPU, [`../kernels`](../kernels) replaces them with the engine's own Metal kernels (see its folder).

## Speed

60 s of audio (three 20 s pieces) on an M4 Mac mini, model already loaded:

| Engine | Time |
|---|---|
| Transformers, CPU | 0.71 s |
| Transformers, MPS | 0.41 s |
| Transformers, MPS with the Metal kernels | 0.33 s |
| tinyasr.blood, GPU (encoder + decoder) | 0.20 s |

On the Apple GPU the model can use the engine's own Metal kernels for its attention, feed-forward, convolution and
norm layers (source in [`../kernels`](../kernels)). They are off by default. Turn them on with `metal_kernels=True`:

```python
asr = pipeline(
    "automatic-speech-recognition",
    model="mahimairaja/tinyasr.blood",
    trust_remote_code=True,
    device="mps",
    model_kwargs={"metal_kernels": True},
)
```

The first run downloads a prebuilt kernel (about 50 KB) for your PyTorch version (2.10 to 2.16, Apple Silicon) from the
Hugging Face repo, or from the [kernels-v1 release](https://github.com/mahimairaja/tinyasr.blood/releases/tag/kernels-v1)
on GitHub. To use your own build instead, run `cd kernels && nix run .#build-and-copy -L` and set
`TINYASR_KERNELS=$PWD/build`.

## Weights

TinyASR publishes float32 training weights next to its quantized `.tzf` files. The apps run the `.tzf` weights, and
so does this port. The training weights also load (same tensor names), but they transcribe differently: on the same
103 clips they give 11.49% WER, against 10.03% for the shipped weights.

## Known limits

- Batches run one piece at a time; there is no batched beam search yet.
- The beam search runs in Python, on the CPU with cached weights (it makes many tiny steps, which the CPU runs
  faster than GPU launches).
- No timestamps yet.
- The `zipformer` model type is not in the ASR pipeline's list of transducers upstream, so this package registers a
  small subclass of the pipeline that adds it. Other models run exactly as in the stock pipeline.

## License

The model code here is a port of TinyASR, which is Apache 2.0. The weights are TinyASR's, under its license.
