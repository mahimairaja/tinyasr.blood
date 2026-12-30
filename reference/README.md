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
