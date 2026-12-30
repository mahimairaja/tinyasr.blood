# Rust reference (transcribe20)

`transcribe20.rs` runs tinyasr's own Rust code over a WAV file with exactly the
pipeline `tinyasr-blood transcribe` uses (20 s pieces, beam 4, the same text
tidy-up), so the two can be compared word for word and timed side by side.

tinyasr keeps the modules it needs private, so the example needs a small patch
that only makes them `pub`:

```sh
git clone https://github.com/dkaraush/tinyasr && cd tinyasr
git checkout c2e03f2            # the commit this port was checked against
git apply /path/to/tinyasr.blood/reference/tinyasr-lib.patch
cp /path/to/tinyasr.blood/reference/transcribe20.rs examples/
cargo build --release --example transcribe20
./target/release/examples/transcribe20 en.tzf FILE.wav 4   # 4 threads (default 1)
```

Timings go to stderr, the transcript to stdout.

## The other two modes

- `transcribe --vad` is checked against tinyasr's own `examples/filetx.rs`, unchanged:
  `./target/release/examples/filetx en.tzf silero_vad.onnx FILE.wav 4`.
- `live` is checked against `livetx.rs`, which runs tinyasr's live `Session` over a WAV with a
  clock that counts every re-decode as instant, so both sides re-decode at the same moments.
  `tinyasr-session.patch` lets `TA_SKIP_STREAM=1` run the session in its second-pass-only mode,
  the mode `tinyasr-blood live` uses. Compare its "C" lines with
  `tinyasr-blood live en.tzf --vad silero_vad.onnx FILE.wav --events --zero-clock`:

```sh
git apply /path/to/tinyasr.blood/reference/tinyasr-session.patch
cp /path/to/tinyasr.blood/reference/livetx.rs examples/
cargo build --release --example livetx
TA_SKIP_STREAM=1 ./target/release/examples/livetx en.tzf silero_vad.onnx FILE.wav 4
```
