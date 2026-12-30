<p align="center"><img src="assets/banner.png" alt="tinyasr.blood" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="tinyasr.blood: 10 minutes of speech in 3.2 seconds on an M4 MacBook, then live transcription" width="100%"></p>

# tinyasr.blood

**Turn 10 minutes of speech into text in about 3 seconds, on your own Mac.**

Give it a recording, or just talk to it. The work happens on your Mac, so there is no API key and no per-minute bill.

| 10 minutes of speech, M4 MacBook, model loading included | tinyasr.blood | TinyASR, 4 threads |
|---|---|---|
| Cut at silences (use this one) | **about 3 s** | 3.9 s |
| Cut every 20 seconds, a few words can go missing | **about 1.5 s** | 2.3 s |

Download: [huggingface.co/mahimairaja/tinyasr.blood](https://huggingface.co/mahimairaja/tinyasr.blood)

## Try it

You need an Apple Silicon Mac on macOS 15 or later.

```sh
hf download mahimairaja/tinyasr.blood --local-dir tinyasr.blood && cd tinyasr.blood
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

Without `--mic` or a file, `live` reads raw 16 kHz audio from stdin. Add `--time` to `transcribe` to see where the time goes.

## Does it match TinyASR?

Almost. We ran the same 10 minute recording (608 s) through both:

| Mode | tinyasr.blood | TinyASR | Difference |
|---|---|---|---|
| Cut at silences | 1,797 words | 1,797 words | 2 commas |
| Live | 1,790 words | 1,790 words | 3 punctuation marks |
| Cut every 20 seconds | 1,749 words | 1,749 words | 4 words |

The test is one 608 second English recording, on an M4 MacBook with 16 GB. To run the 20 second test yourself: `scripts/bench.sh MODEL.tzf FILE.wav`.

## Good to know

- Only English is tested. The model also knows Spanish, Italian and Portuguese.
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
