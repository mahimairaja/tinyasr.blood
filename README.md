<p align="center"><img src="assets/banner.png" alt="tinyasr.blood" width="100%"></p>

# tinyasr.blood

**Turn 10 minutes of speech into text in about 1.5 seconds, on your own Mac.**

You record a meeting, a call or a lecture, and then you wait for the transcript.
tinyasr.blood takes that wait away. It is one small command-line tool (770 KB) and one
model file (32 MB download). You give it a recording, it gives you the text. The
work happens on your Mac's GPU, so there is no API key and no per-minute bill,
and your CPU stays free for whatever else you are doing.

| 10 minutes of speech on an M4 MacBook | Time | CPU time used |
|---|---|---|
| **tinyasr.blood** | **about 1.5 s** | **0.6 s** |
| TinyASR's own engine, 4 threads | about 2.3 s | 8.7 s |
| TinyASR's own engine, 1 thread | about 6.1 s | not measured |

These times include loading the model.

Download: [huggingface.co/mahimairaja/tinyasr.blood](https://huggingface.co/mahimairaja/tinyasr.blood)

## Try it

You need an Apple Silicon Mac on macOS 15 or later, and the
[hf CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```sh
hf download mahimairaja/tinyasr.blood --local-dir tinyasr.blood && cd tinyasr.blood
chmod +x tinyasr-blood && xattr -c tinyasr-blood && gunzip -k en-es-it-pt.tzf.gz
./tinyasr-blood transcribe en-es-it-pt.tzf your-audio.wav --time
```

Your recording has to be a 16 kHz, mono, 16-bit WAV. If it is anything else, convert it first:

```sh
ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le your-audio.wav
```

This is what a real run looks like, shortened:

```text
$ ./tinyasr-blood transcribe en-es-it-pt.tzf call.wav --time
The town library opened its doors at nine every morning, and by a quarter past
the reading room was already half full. Students spread their notes across ...
...
audio 608.477 s, 31 pieces; load 0.195 s, wav+fbank 0.057 s, encoder 1.140 s (gpu),
decoder 0.223 s, text 0.001 s, total 1.615 s
```

The `xattr -c` step is there because the tool is not notarized by Apple yet.

The tool is also in this repo's `dist/` folder (check it with
`shasum -a 256 -c dist/tinyasr-blood.sha256`).

## Is it right for you?

It is a good fit today if you have:

- recordings that run for minutes, in English
- an Apple Silicon Mac
- audio you would rather not upload anywhere

Please wait, or use [TinyASR](https://github.com/dkaraush/tinyasr) itself, if you need:

- **Every word.** This version cuts the audio every 20 seconds, even in the middle
  of a sentence, so words at a cut can go missing. On our 10 minute test it wrote
  1,749 words, and TinyASR's own file mode wrote 1,797. Cutting at pauses is the
  next thing being built.
- **Live captions.** It reads finished files. Streaming comes after that.
- **Short clips.** A 7 second clip takes 0.27 s here and 0.10 s with TinyASR's
  engine, because starting the GPU costs about 0.2 s.
- **Spanish, Italian or Portuguese.** The model knows them, but we have only tested English.
- **Intel Macs, Linux or Windows.** Not supported.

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

## Why it is fast

80 to 90% of TinyASR's time goes into one part of the model, the encoder, which
turns sound into something the rest of the model can read. TinyASR runs it on the
CPU. We rebuilt that part for the Mac GPU, in a language called
[Blood](https://github.com/anomalyco/blood) with Metal kernels written by hand.

- **Encoder** (Zipformer): on the GPU, four 20 s pieces at a time.
- **Beam search** (width 4): on the GPU, one kernel per piece.
- **Reading the WAV, audio features and text tidy-up:** on the CPU, ported from
  TinyASR's Rust code. They take about 0.05 s for 10 minutes of audio.

## The model

The speech model is [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR),
made by [dkaraush](https://github.com/dkaraush/tinyasr) and published by Telegram.
All the credit for how well it understands speech goes there. We did not train or
change it: the engine loads their
[en-es-it-pt model](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/models/en-es-it-pt.tzf.gz)
exactly as published. What we built is the engine that runs it.

This is an independent project. It is not made by, or affiliated with, the TinyASR authors.

## Full benchmark

Apple M4 MacBook, 16 GB. 608 s of English speech made with macOS text-to-speech
voices, 16 kHz mono, not real calls. Both engines use the same model file, the
same 20 s pieces, the same beam width and the same text tidy-up. Wall clock,
model load included, 2 runs each:

| Engine | Run 1 | Run 2 |
|---|---|---|
| tinyasr.blood (GPU) | 1.53 s | 1.39 s |
| TinyASR Rust, 4 threads | 2.28 s | 2.25 s |
| TinyASR Rust, 1 thread | 6.13 s | 6.13 s |

The run shown above took 1.62 s, so expect a little movement between runs.

| Stage | tinyasr.blood | Rust, 4 threads | Rust, 1 thread |
|---|---|---|---|
| Encoder, all 31 pieces | 0.94 to 1.06 s | 1.80 s | 5.51 s |
| Beam search, all 31 pieces | 0.23 s | 0.37 to 0.39 s | 0.54 s |

To reproduce: `scripts/bench.sh MODEL.tzf FILE.wav [path/to/transcribe20]`. The Rust
comparison program and how to build it are in [reference/](reference/README.md).

Loading the model takes 0.17 s here and 0.07 s in TinyASR's engine. The first run after a download takes about 0.3 s longer, while macOS prepares the GPU code.

## Does the text match TinyASR?

With the same 20 s cuts on both sides, almost word for word. The 7 second clip is
identical. On the 10 minute file, 4 of 1,749 words differ:

| TinyASR Rust | tinyasr.blood |
|---|---|
| legs feel fresh. The smarter approach | legs feel fresh, the smarter approach |
| slower than feed | slower than feet |
| the final 10 kilometers | the final 10 km |
| onions, carrots, and celery | onions, carrots and celery |

TinyASR's CPU encoder rounds numbers to 8 bits to save time, and ours keeps full
32-bit numbers, so a few close calls land differently. When we fed TinyASR's own
encoder output into our beam search, the transcript matched word for word.

## What is coming

- **v0.2:** cut at pauses instead of every 20 seconds, using TinyASR's own voice
  and end-of-turn detection. Being built now.
- **v0.3:** streaming transcription. Planned after v0.2.

## Credits and licenses

- **Model and original engine:** [tinyasr](https://github.com/dkaraush/tinyasr) by
  dkaraush, Apache-2.0. Our encoder, decoder, audio features and text code are
  ports of its Rust source.
- **Training data behind the model:** mainly
  [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet), CC BY 3.0.
- **Metal bridge:** adapted from [whisper.blood](https://github.com/Heman10x-NGU/whisper.blood),
  itself from [llama.blood](https://github.com/Heman10x-NGU/llama.blood), by Hemant, MIT.
- **This engine:** Apache-2.0. Full notices are in `NOTICE`.
