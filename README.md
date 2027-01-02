<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo-light.png" alt="tinyasr.blood" width="420">
  </picture>
</p>

<h3 align="center">Speech to text on your Mac's GPU. 10 minutes of audio in about 3 seconds.</h3>

<p align="center">
  <a href="https://huggingface.co/mahimairaja/tinyasr.blood"><img src="https://img.shields.io/badge/download-Hugging%20Face-f2cc60?style=flat-square&labelColor=0d1117" alt="Download on Hugging Face"></a>
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-79c0ff?style=flat-square&labelColor=0d1117" alt="macOS on Apple Silicon">
  <img src="https://img.shields.io/badge/GPU-Metal-d2a8ff?style=flat-square&labelColor=0d1117" alt="Metal GPU">
  <a href="https://huggingface.co/TelegramMessenger/TinyASR"><img src="https://img.shields.io/badge/model-TinyASR%2C%20unchanged-ff7b72?style=flat-square&labelColor=0d1117" alt="Model: TinyASR, unchanged"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-7ee787?style=flat-square&labelColor=0d1117" alt="Apache-2.0 license">
</p>

Give it a recording, or just talk to it. It runs [TinyASR](https://github.com/dkaraush/tinyasr)'s speech model on the Mac GPU, so there is no API key and no per-minute bill.

<p align="center"><img src="assets/demo.gif" alt="tinyasr.blood: 10 minutes of speech in 3.2 seconds on an M4 Mac mini, then live transcription" width="100%"></p>

| 10 minutes of speech, M4 Mac mini, model loading included | tinyasr.blood | TinyASR, 4 threads |
|---|---|---|
| Cut at silences (use this one) | **about 3 s** | 3.9 s |
| Cut every 20 seconds, a few words can go missing | **about 1.5 s** | 2.3 s |

<p align="center">
  <a href="https://github.com/sponsors/mahimairaja"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sponsor-spots-dark.svg">
    <img src="assets/sponsor-spots-light.svg" alt="Three open sponsor spots: one headline and two featured" width="100%">
  </picture></a>
</p>

<p align="center"><sub><a href="https://github.com/sponsors/mahimairaja">Sponsor this project</a> from $5 a month. The top three logos show here and on the <a href="https://github.com/mahimairaja/voiceai">voiceai</a> list. Sponsors never change the code or the test results.</sub></p>

## Try it

You need an Apple Silicon Mac on macOS 15 or later.

```sh
hf download mahimairaja/tinyasr.blood tinyasr-blood en-es-it-pt.tzf.gz silero_vad.onnx --local-dir tinyasr.blood && cd tinyasr.blood
chmod +x tinyasr-blood && xattr -c tinyasr-blood && gunzip -k en-es-it-pt.tzf.gz
```

**A recording** (the first line converts it to the 16 kHz mono WAV the tool needs):

```sh
ffmpeg -i your-audio.m4a -ar 16000 -ac 1 -c:a pcm_s16le your-audio.wav
./tinyasr-blood transcribe en-es-it-pt.tzf your-audio.wav --vad silero_vad.onnx
```

**Your microphone.** Finished sentences print as you talk, and Ctrl-C stops it:

```sh
./tinyasr-blood live en-es-it-pt.tzf --vad silero_vad.onnx --mic
```

`xattr -c` is there because the tool is not notarized by Apple yet.

## Options

| Command | What it does |
|---|---|
| `transcribe MODEL FILE.wav --vad silero_vad.onnx` | Cuts at silences |
| `transcribe MODEL FILE.wav` | Cuts every 20 seconds: faster, but words at a cut can go missing |
| `live MODEL --vad silero_vad.onnx --mic` | Listens to the built-in microphone |
| `live MODEL --vad silero_vad.onnx FILE.wav` | Runs a recording through live mode |

Without `--mic` or a file, `live` reads raw 16 kHz audio from stdin. Pass `--lang CODE` or `--lang INDEX` (for example `--lang es` or `--lang 1`) to pick the language (default: the model's first, English). Add `--time` to `transcribe` to see where the time goes.

## Does it match TinyASR?

Almost. We ran the same 10 minute recording (608 s) through both:

| Mode | tinyasr.blood | TinyASR | Difference |
|---|---|---|---|
| Cut at silences | 1,797 words | 1,797 words | 2 commas |
| Live | 1,790 words | 1,790 words | 3 punctuation marks |
| Cut every 20 seconds | 1,749 words | 1,749 words | 4 words |

The test is one 608 second English recording, on an M4 Mac mini with 16 GB. To run the 20 second test yourself: `scripts/bench.sh MODEL.tzf FILE.wav`.

## Good to know

- English is tested on 103 recordings. Spanish, Italian and Portuguese (`--lang es`, `it`, `pt`) are checked against TinyASR on a few synthetic clips only.
- For clips of a few seconds, [TinyASR](https://github.com/dkaraush/tinyasr) itself is faster, because starting the GPU takes about 0.2 s.
- Intel Macs, Linux and Windows are not supported.

## Why it is fast

Most of TinyASR's time goes into the encoder, the part that turns sound into something the rest of the model can read. TinyASR runs it on the CPU. We rebuilt it for the Mac GPU, in [Blood](https://github.com/anomalyco/blood) with Metal kernels written by hand.

## Build from source

You need [Blood 0.0.26](https://github.com/anomalyco/blood/releases) and the Xcode command line tools.

```sh
git clone https://github.com/mahimairaja/tinyasr.blood && cd tinyasr.blood
blood build --release -o tinyasr-blood
```

If you change `kernels.metal`, run `scripts/embed_kernels.sh` before you build.

## Credits

- **Speech model and original engine:** [TinyASR](https://github.com/dkaraush/tinyasr) by dkaraush, Apache-2.0. The model is not retrained or changed, and our code is a port of its Rust source. It was trained mainly on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3), CC BY 3.0.
- **Silence detection:** [Silero VAD](https://github.com/snakers4/silero-vad), MIT.
- **Metal bridge:** adapted from [whisper.blood](https://github.com/Heman10x-NGU/whisper.blood), itself from [llama.blood](https://github.com/Heman10x-NGU/llama.blood), by Hemant, MIT.
- **This engine:** Apache-2.0. All notices are in `NOTICE`.

This is an independent project, not affiliated with the TinyASR authors.
