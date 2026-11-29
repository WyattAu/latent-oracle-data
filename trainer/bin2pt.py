#!/usr/bin/env python3
"""Convert an engine .bin blob (LONW f32) back to a .pt state_dict.

Enables export_int8.py on runs whose .pt was lost (the blob layout is
fully determined by ChessNet.blob_tensors() + the 28-byte header).
"""
import argparse, os, struct, sys

import numpy as np
import torch

sys.path.insert(0, "/home/wyatt/dev/src/github.com/WyattAu/latent-oracle-data/trainer")
from model import ChessNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.bin, "rb") as f:
        hdr = f.read(28)
        magic, version, d, layers, heads, dff, dpol = struct.unpack("<IIIIIII", hdr)
        assert magic == 0x574E4F4C, f"bad blob magic {magic:#x}"
        m = ChessNet(d, layers, heads, dff, dpol,
                     gab=(version == 2 or version == 3), v3=(version == 3))
        with torch.no_grad():
            for t in m.blob_tensors():
                n = t.numel()
                buf = f.read(4 * n)
                assert len(buf) == 4 * n, "truncated blob"
                t.copy_(torch.from_numpy(np.frombuffer(buf, dtype="<f4").copy())
                        .view(t.shape).to(torch.float32))
        rest = f.read()
        assert rest == b"", f"{len(rest)} trailing bytes"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(m.state_dict(), a.out)
    print(f"{a.bin}: v{version} d={d} layers={layers} -> {a.out}")


if __name__ == "__main__":
    main()
