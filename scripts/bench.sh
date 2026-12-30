#!/bin/sh
# Reproduces the README benchmark: end-to-end wall clock (model load included), 2 runs each.
#
#   scripts/bench.sh MODEL.tzf FILE.wav [TRANSCRIBE20]
#
# TRANSCRIBE20 is the Rust reference built from reference/ (see reference/README.md).
# Without it only tinyasr-blood is timed. Transcripts go to bench-out/ for diffing.
set -e
MODEL=$1; WAV=$2; RUST=$3
[ -n "$MODEL" ] && [ -n "$WAV" ] || { echo "usage: $0 MODEL.tzf FILE.wav [TRANSCRIBE20]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")/.." && pwd)
BLOOD=${BLOOD:-$HERE/dist/tinyasr-blood}
[ -x "$BLOOD" ] || BLOOD=$HERE/tinyasr-blood
OUT=bench-out; mkdir -p "$OUT"
KEEP=""; command -v caffeinate >/dev/null && KEEP="caffeinate -i"

wall() { # name, output file, command...
    name=$1; out=$2; shift 2
    for r in 1 2; do
        t=$( { /usr/bin/time -p $KEEP sh -c 'exec "$@" > "$0" 2>/dev/null' "$out" "$@"; } 2>&1 | awk '/^real/ {print $2}')
        printf '%-28s run %s  %6s s\n' "$name" "$r" "$t"
    done
}

echo "audio: $WAV"
wall "tinyasr-blood (GPU)" "$OUT/blood.txt" "$BLOOD" transcribe "$MODEL" "$WAV"
if [ -n "$RUST" ]; then
    wall "tinyasr Rust, 4 threads" "$OUT/rust_t4.txt" "$RUST" "$MODEL" "$WAV" 4
    wall "tinyasr Rust, 1 thread" "$OUT/rust_t1.txt" "$RUST" "$MODEL" "$WAV" 1
    if cmp -s "$OUT/blood.txt" "$OUT/rust_t4.txt"; then echo "transcripts: identical"
    else echo "transcripts differ: diff $OUT/rust_t4.txt $OUT/blood.txt"; fi
fi
