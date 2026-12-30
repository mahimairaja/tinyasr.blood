# tinyasr.blood

A faster Mac engine for [tinyasr](https://github.com/dkaraush/tinyasr), written in
[Blood](https://github.com/anomalyco/blood) with Apple Metal compute kernels.

This is **not a new model**. It runs tinyasr's own published model files, unchanged,
and does the same maths on the Apple GPU instead of the CPU. You give it a WAV file,
it gives you the text.

```
$ tinyasr-blood transcribe en.tzf meeting.wav --time
...
audio 608.477 s, 31 pieces; load 0.164 s, wav+fbank 0.045 s, encoder 0.904 s (gpu), decoder 0.214 s, text 0.000 s, total 1.327 s
```

## Benchmark (Apple M4, 16 GB)

End-to-end wall clock for a 10 minute (608 s) 16 kHz mono recording, model load
included, 2 runs each. Same model file (`en-es-it-pt`, English), same pipeline
(20 s pieces, beam search width 4, same text tidy-up).

| Engine | Run 1 | Run 2 | Speed vs audio |
|---|---|---|---|
| **tinyasr-blood** (encoder and beam search on the GPU) | **1.53 s** | **1.39 s** | ~420x real time |
| tinyasr Rust, 4 threads | 2.28 s | 2.25 s | ~270x real time |
| tinyasr Rust, 1 thread | 6.13 s | 6.13 s | ~100x real time |

Where the time goes in tinyasr-blood (run 2): model load 0.17 s, WAV read and
features 0.05 s, encoder 0.94 s, beam search 0.23 s.

On short clips the GPU does not pay off yet: a 7 s clip takes 0.27 s here against
0.10 s for Rust at 4 threads, because loading the model and preparing the GPU
pipelines costs about 0.2 s before any audio is touched. tinyasr-blood is built
for files that run for minutes.

Reproduce with `scripts/bench.sh` (see below).

### Does it give the same text?

- Features (log-mel fbank) match tinyasr to within 9.5e-7 (max abs, 31 pieces).
- A 7 s clip: identical transcript.
- The 10 minute recording: 1749 words on both sides, 4 differ (0.2%), for example
  `fresh. The smarter` vs `fresh, the smarter` and `10 kilometers` vs `10 km`.
  The cause is in tinyasr's CPU encoder, which rounds its activations to 8 bits
  inside each matrix multiply; the GPU encoder keeps them in 32-bit floats. Fed
  tinyasr's own encoder output, the GPU beam search here gives a transcript that
  is identical, word for word, to tinyasr's.

## Get it

### Prebuilt binary (Apple Silicon, macOS 15 or later)

```sh
curl -LO https://github.com/mahimairaja/tinyasr.blood/raw/main/dist/tinyasr-blood
curl -LO https://github.com/mahimairaja/tinyasr.blood/raw/main/dist/tinyasr-blood.sha256
shasum -a 256 -c tinyasr-blood.sha256
chmod +x tinyasr-blood
xattr -d com.apple.quarantine tinyasr-blood 2>/dev/null || true
```

The binary is not notarized, which is why the last line clears the download flag.
It carries its own Metal shaders, so it is the only file you need besides a model.

### Build from source

You need [Blood 0.0.26](https://github.com/anomalyco/blood/releases) and the Xcode command line tools
(for the Metal and Foundation frameworks).

```sh
curl -fsSL https://blood-lang.org/install.sh | sh     # Blood's installer; this repo was built with 0.0.26
export PATH="$HOME/.blood/bin:$PATH"
git clone https://github.com/mahimairaja/tinyasr.blood && cd tinyasr.blood
blood build --release -o tinyasr-blood
```

If you change `kernels.metal`, run `scripts/embed_kernels.sh` before building so
the binary picks up the new shaders. To try shader changes without rebuilding,
point `TA_KERNELS` at a `.metal` file.

### Get a model

Models are not part of this repository. Download one from tinyasr's
[Hugging Face page](https://huggingface.co/TelegramMessenger/TinyASR) and unzip it:

```sh
curl -L -o en.tzf.gz https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz
gunzip en.tzf.gz
```

This is the model every number above was measured with.

## Usage

```sh
tinyasr-blood transcribe MODEL.tzf FILE.wav [--time] [--cpu] [--batch N]
```

- Input must be a 16 kHz, mono, 16-bit PCM WAV. Anything else is refused with the
  format it found and a conversion command:
  `ffmpeg -i IN -ar 16000 -ac 1 -c:a pcm_s16le OUT.wav`
- Output is one line of text per 20 s of audio, on stdout.
- `--time` prints stage timings on stderr.
- `--cpu` runs the encoder on the CPU instead (slow; for checking the GPU path).
- `--batch N` sets how many 20 s pieces go through the GPU encoder together (default 4).

## Limits

- Apple Silicon Macs only (Metal). There is no CUDA or Linux GPU path.
- File transcription, not streaming or live microphone input.
- English only so far (the first language of the `en-es-it-pt` model). Other
  tinyasr models have not been tested.
- The audio is cut into fixed 20 s pieces, so a word that falls on a cut can be
  split or dropped. tinyasr's own app pipeline cuts on silence (voice activity
  detection) and detects end of turn; that part is not ported yet.
- Peak memory is about 1.4 GB for a 10 minute file (GPU buffers included).

## Layout

| File | What it is |
|---|---|
| `gmain.blood` | Command line, the `transcribe` pipeline and stage timings |
| `wav.blood` | WAV reader (RIFF chunks, format checks) |
| `fbank.blood` | 80-bin log-mel features, ported from tinyasr's `fbank.rs` |
| `tzf.blood` | Reader for tinyasr's TZF model files |
| `encoder.blood` | Zipformer encoder on the CPU (reference and `--cpu`) |
| `gpu_encoder.blood` | The same encoder on the GPU |
| `rnnt.blood`, `gdec.blood` | Transducer decoder and joiner; GPU beam search driver |
| `text.blood` | Tokens to words, capitals, quotes, final full stop |
| `kernels.metal` | All Metal compute kernels |
| `kernels_embed.blood` | `kernels.metal` embedded as a string (generated) |
| `dev.blood`, `metal_bridge.m` | Metal device, buffers and dispatch |
| `reference/` | Rust program that runs tinyasr with the same pipeline, for comparison |
| `scripts/bench.sh` | Reproduces the benchmark table |
| `dist/` | Prebuilt arm64 binary and its sha256 |

## Benchmark script

```sh
scripts/bench.sh en.tzf meeting.wav                    # tinyasr-blood only
scripts/bench.sh en.tzf meeting.wav path/to/transcribe20   # plus tinyasr Rust at 4 and 1 threads
```

Building `transcribe20` is described in [reference/README.md](reference/README.md).
The script also says whether the two transcripts are identical.

## Credits

- [tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush: the model, its file
  format and the Rust engine this ports. Apache-2.0.
- [whisper.blood](https://github.com/Heman10x-NGU/whisper.blood) and
  [llama.blood](https://github.com/Heman10x-NGU/llama.blood) by Hemant: the
  Objective-C Metal bridge this started from. MIT.
- tinyasr's models were trained mainly on
  [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0).

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party notices are in [NOTICE](NOTICE).
