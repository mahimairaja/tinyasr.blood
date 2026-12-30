# tinyasr.blood

The same TinyASR model, run on the Mac GPU. On an M4 MacBook it transcribes
10 minutes of speech in about 1.4 s, model load included. That is about 1.6x
faster than TinyASR's own Rust engine on 4 threads and 4.4x faster than it on
1 thread, and it uses about 0.6 s of CPU time instead of 8.7 s, so the CPU stays
free for other work.

> **Not a new model.** It runs
> [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)'s
> published `en-es-it-pt` model file, unchanged. What is new is the engine that runs it.
> This is an unofficial project, not made by or affiliated with the TinyASR
> authors ([dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)).

Model card and download: [huggingface.co/mahimairaja/tinyasr.blood](https://huggingface.co/mahimairaja/tinyasr.blood)

## Quick start

Apple Silicon Mac, macOS 15 or later, with the
[hf CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
hf download mahimairaja/tinyasr.blood --local-dir tinyasr.blood && cd tinyasr.blood
chmod +x tinyasr-blood && xattr -c tinyasr-blood && gunzip -k en-es-it-pt.tzf.gz
./tinyasr-blood transcribe en-es-it-pt.tzf your-audio.wav
```

The input must be a 16 kHz, mono, 16-bit WAV. To convert anything else:

```sh
ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le your-audio.wav
```

Add `--time` to see how long each stage took.

Or use the binary in this repo's `dist/` folder (check it with
`shasum -a 256 -c dist/tinyasr-blood.sha256`) and get the model from TinyASR's
[models/en-es-it-pt.tzf.gz](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/models/en-es-it-pt.tzf.gz).
The Hugging Face repo above carries the same binary plus that model file, byte
for byte, so one download is enough.

## Build from source

You need [Blood 0.0.26](https://github.com/anomalyco/blood/releases) and the
Xcode command line tools (for the Metal and Foundation frameworks).

```sh
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"
git clone https://github.com/mahimairaja/tinyasr.blood && cd tinyasr.blood
blood build --release -o tinyasr-blood
```

If you change `kernels.metal`, run `scripts/embed_kernels.sh` before building so
the binary picks up the new shaders. To try shader changes without rebuilding,
point `TA_KERNELS` at a `.metal` file.

## Usage

```sh
tinyasr-blood transcribe MODEL.tzf FILE.wav [--time] [--cpu] [--batch N]
```

- Output is one line of text per 20 s of audio, on stdout.
- `--time` prints stage timings on stderr.
- `--cpu` runs the encoder on the CPU instead (slow, for checking the GPU path).
- `--batch N` sets how many 20 s pieces go through the GPU encoder together (default 4).
- Other WAV formats are refused with the format found and the ffmpeg command to convert.

## Benchmark

Apple M4 MacBook, 16 GB. The test audio is 608 s of English speech made with
macOS text-to-speech voices, 16 kHz mono. Same model file and same pipeline on
both engines: 20 s pieces, beam search width 4, the same text tidy-up.

End to end, model load included, wall clock, 2 runs each:

| Engine | Run 1 | Run 2 | CPU time | Speed vs audio |
|---|---|---|---|---|
| tinyasr.blood (GPU) | 1.53 s | 1.39 s | 0.6 s | about 420x real time |
| TinyASR Rust, 4 threads | 2.28 s | 2.25 s | 8.7 s | about 270x real time |
| TinyASR Rust, 1 thread | 6.13 s | 6.13 s | | about 100x real time |

The two main stages on their own (same runs):

| Stage | tinyasr.blood | Rust, 4 threads | Rust, 1 thread |
|---|---|---|---|
| Encoder (all 31 pieces) | 0.94 to 1.06 s | 1.80 s | 5.51 s |
| Beam search (all 31 pieces) | 0.23 s | 0.37 to 0.39 s | 0.54 s |

The rest is model load (0.17 s against 0.07 s) and reading the WAV and computing
features (0.05 s).

To reproduce: `scripts/bench.sh MODEL.tzf FILE.wav [path/to/transcribe20]`. The Rust
comparison program and how to build it are in [reference/](reference/README.md).

Short clips do not gain yet. A 7 s clip takes 0.27 s here against 0.10 s for Rust
on 4 threads, because starting the GPU and loading the model costs about 0.2 s
before any audio is touched. This engine is meant for recordings that run for
minutes.

## Accuracy

- Audio features (80-bin log-mel fbank) match TinyASR's to within 9.5e-7.
- 7 s clip: the transcript is identical.
- 10 minute file: 1,749 words on both sides, and 4 of them differ:

| TinyASR Rust | tinyasr.blood |
|---|---|
| legs feel fresh. The smarter approach | legs feel fresh, the smarter approach |
| slower than feed | slower than feet |
| the final 10 kilometers | the final 10 km |
| onions, carrots, and celery | onions, carrots and celery |

The cause is TinyASR's CPU encoder, which rounds its activations to 8-bit
integers inside each matrix multiply for speed. The GPU encoder keeps them as
32-bit floats, so a few close calls go the other way. To check that the rest
matches, I fed TinyASR's own encoder output into the GPU beam search here: the
transcript came out identical to TinyASR's, word for word.

## How it works

The engine is written in [Blood](https://github.com/anomalyco/blood), a systems
language, with the heavy maths in Apple Metal compute kernels.

- The Zipformer encoder runs on the GPU, four 20 s pieces at a time.
- The transducer beam search runs on the GPU as one kernel per piece: decoder,
  joiner, log-softmax and top-k for every frame, with the int8 joiner weights
  read as the model file stores them.
- WAV reading, fbank features and the text tidy-up (capitals, quotes, final full
  stop) are ports of TinyASR's Rust code and run on the CPU.

## Limits

- Apple Silicon Macs on macOS 15 or later only. No Intel Macs, Linux or Windows.
- 16 kHz, mono, 16-bit WAV input only.
- File transcription only, not streaming or live microphone input.
- Audio is cut into fixed 20 s pieces, so a word that falls on a cut can be split.
- Short clips are slower than TinyASR's Rust engine: 0.27 s against 0.10 s for a 7 s clip.
- The first run after a download takes about 0.3 s longer while macOS compiles
  and caches the Metal shaders.
- Only English has been tested. The model also covers Spanish, Italian and
  Portuguese, which have not been tested with this engine.
- The binary is not notarized by Apple, which is why the quick start clears its
  download flag with `xattr -c`.

## Roadmap

- Port TinyASR's voice activity detection and end-of-turn detection, so audio is
  cut at silences instead of every 20 s.
- Streaming transcription.

## Layout

| File | What it is |
|---|---|
| `gmain.blood` | Command line, the `transcribe` pipeline and stage timings |
| `wav.blood` | WAV reader (RIFF chunks, format checks) |
| `fbank.blood` | 80-bin log-mel features, ported from tinyasr's `fbank.rs` |
| `tzf.blood` | Reader for TinyASR's TZF model files |
| `encoder.blood` | Zipformer encoder on the CPU (reference and `--cpu`) |
| `gpu_encoder.blood` | The same encoder on the GPU |
| `rnnt.blood`, `gdec.blood` | Transducer decoder and joiner; GPU beam search driver |
| `text.blood` | Tokens to words, capitals, quotes, final full stop |
| `kernels.metal` | All Metal compute kernels |
| `kernels_embed.blood` | `kernels.metal` embedded as a string (generated) |
| `dev.blood`, `metal_bridge.m` | Metal device, buffers and dispatch |
| `reference/` | Rust program that runs TinyASR with the same pipeline, for comparison |
| `scripts/bench.sh` | Reproduces the benchmark tables |
| `dist/` | Prebuilt arm64 binary and its sha256 |

## Credits and licenses

- Model: [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR),
  from [tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush. Apache-2.0.
  The encoder, decoder, fbank and text code here are ports of tinyasr's Rust source.
- Training data: the TinyASR models were trained mainly on
  [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet), CC BY 3.0.
- Metal bridge: adapted from [whisper.blood](https://github.com/Heman10x-NGU/whisper.blood),
  itself from [llama.blood](https://github.com/Heman10x-NGU/llama.blood), by Hemant. MIT.
- This engine: Apache-2.0, see [LICENSE](LICENSE). Full notices are in [NOTICE](NOTICE).
