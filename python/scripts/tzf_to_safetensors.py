#!/usr/bin/env python3
"""Convert a tinyasr .tzf model file to safetensors.

    scripts/tzf_to_safetensors.py MODEL.tzf OUT_DIR

Integer (INT4/INT8) tensors are dequantized to float32 exactly as the engines do on load (code * scale, per row
and group), so the PyTorch model runs the same weights as the shipped runtime. Writes OUT_DIR/model.safetensors
(tensor names as in the file), OUT_DIR/tzf_config.json (settings and text settings) and OUT_DIR/pieces.json
(the BPE pieces).
"""

import json
import os
import struct
import sys

import numpy as np
from safetensors.numpy import save_file


class Reader:
    def __init__(self, b):
        self.b, self.p = b, 0

    def need(self, n):
        if self.p + n > len(self.b):
            raise ValueError(f"truncated at byte {self.p}")

    def u8(self):
        self.need(1)
        v = self.b[self.p]
        self.p += 1
        return v

    def u16(self):
        self.need(2)
        (v,) = struct.unpack_from("<H", self.b, self.p)
        self.p += 2
        return v

    def u32(self):
        self.need(4)
        (v,) = struct.unpack_from("<I", self.b, self.p)
        self.p += 4
        return v

    def s(self):
        n = self.u16()
        self.need(n)
        v = self.b[self.p : self.p + n].decode("utf-8", "replace")
        self.p += n
        return v

    def align4(self):
        self.p += (4 - self.p % 4) % 4


def parse(b):
    r = Reader(b)
    magic = b[:4].decode()
    if not magic.startswith("TZF"):
        raise ValueError("not a tinyasr model file")
    r.p = 4
    v2, v3 = magic != "TZF1", magic not in ("TZF1", "TZF2")
    cfg = {}
    for _ in range(r.u32()):
        k = r.s()
        cfg[k] = struct.unpack("<i", struct.pack("<I", r.u32()))[0]
    text = {}
    if v3:
        for _ in range(r.u32()):
            k = r.s()
            text[k] = r.s()
    tensors = {}
    for _ in range(r.u32()):
        name = r.s()
        integer = v2 and r.u8() == 1
        dims = [r.u32() for _ in range(r.u8())]
        n = int(np.prod(dims)) if dims else 1
        if not integer:
            r.align4()
            r.need(n * 4)
            tensors[name] = np.frombuffer(b, "<f4", n, r.p).reshape(dims).copy()
            r.p += n * 4
            continue
        bits, group, st = r.u8(), r.u32(), r.u8()
        r.align4()
        rows = dims[0]
        k = n // rows
        row = (k + group - 1) // group * group
        total = rows * row
        raw_len = total if bits == 8 else (total + 1) // 2
        r.need(raw_len)
        raw = np.frombuffer(b, np.uint8, raw_len, r.p)
        r.p += raw_len
        r.align4()
        n_scales = total // group
        sw = 2 if st == 1 else 4
        r.need(n_scales * sw)
        scales = np.frombuffer(b, "<f2" if st == 1 else "<f4", n_scales, r.p).astype(np.float32)
        r.p += n_scales * sw
        if bits == 8:
            codes = raw.view(np.int8).astype(np.float32)
        else:
            nib = np.empty(raw_len * 2, np.uint8)
            nib[0::2], nib[1::2] = raw & 15, raw >> 4
            codes = nib[:total].astype(np.float32) - 8.0
        w = (codes.reshape(rows, row // group, group) * scales.reshape(rows, row // group, 1)).reshape(rows, row)
        tensors[name] = np.ascontiguousarray(w[:, :k]).reshape(dims)
    pieces = [r.s() for _ in range(r.u32())]
    return cfg, text, tensors, pieces


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    with open(sys.argv[1], "rb") as f:
        cfg, text, tensors, pieces = parse(f.read())
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "tzf_config.json"), "w") as f:
        json.dump({"settings": cfg, "text": text}, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "pieces.json"), "w") as f:
        json.dump(pieces, f, ensure_ascii=False)
    print(f"{len(tensors)} tensors, {len(pieces)} pieces, {len(cfg)} settings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
