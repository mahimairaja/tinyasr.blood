"""Checks that every kernel copied into tinyasr_zipformer.metal is the same as in the engine's kernels.metal.

The Nix build sees only this folder, so the Hub kernel carries copies of the engine's shaders. Run this after changing
either file:

    python kernels/scripts/check_shaders.py
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE.parent / "kernels.metal"
COPY = HERE / "tinyasr_zipformer_metal" / "tinyasr_zipformer.metal"
OWN = {"bias_norm"}  # kernels of the Hub kernel only


def functions(text):
    """Kernel name -> its source, from `kernel void name(` to the closing brace at the start of a line."""
    out = {}
    for m in re.finditer(r"^kernel void (\w+)\(.*?^\}", text, re.S | re.M):
        out[m.group(1)] = m.group(0)
    return out


def helpers(text):
    """The shared definitions before the first kernel: function constants, activations, mm tiling."""
    return {line for line in text.splitlines() if re.match(r"(constant |static inline |struct )", line)}


def main():
    engine, copy = ENGINE.read_text(), COPY.read_text()
    e, c = functions(engine), functions(copy)
    bad = []
    for name, src in c.items():
        if name in OWN:
            continue
        if name not in e:
            bad.append(f"{name}: not in {ENGINE.name}")
        elif e[name] != src:
            bad.append(f"{name}: differs from {ENGINE.name}")
    for line in helpers(copy) - helpers(engine):
        bad.append(f"helper differs: {line.strip()}")
    for b in bad:
        print(b)
    print(f"{len(c) - len(OWN & c.keys())} kernels checked against {ENGINE.name}: {'OK' if not bad else 'MISMATCH'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
