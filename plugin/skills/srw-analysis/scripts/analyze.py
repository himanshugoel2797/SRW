"""Analyze an SRW intensity/wavefield file: stats + optional figure.

Adapted from diffman (MIT) — https://github.com/himanshugoel2797/diffman

Usage:
    python analyze.py FILE [--repr intensity|amplitude|phase|real|imag]
                           [--pol both|Ex|Ey] [--energy -1] [--out FIG.png]

Prints a JSON stats block; writes a heatmap+cuts PNG when --out is given.
"""

from __future__ import annotations

import argparse
import json
import sys

import srw_io
import srw_metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--repr", default="intensity",
                    choices=["intensity", "amplitude", "phase", "real", "imag"])
    ap.add_argument("--pol", default="both", choices=["both", "Ex", "Ey"])
    ap.add_argument("--energy", type=int, default=-1)
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    if not srw_io.is_srw_file(args.file):
        print(json.dumps({"warning": "not recognized as an SRW file"}), file=sys.stderr)

    loaded = srw_io.load(args.file)
    if "error" in loaded:
        print(json.dumps(loaded, indent=2))
        return 1

    proj = srw_io.project(loaded, args.repr, polarization=args.pol, energy_slice=args.energy)
    if "error" in proj:
        print(json.dumps(proj, indent=2))
        return 1

    data = proj["data"]
    mesh = proj.get("mesh")
    print(json.dumps({"repr": proj["repr"], "kind": loaded["kind"],
                      "stats": srw_metrics.stats(data, mesh)}, indent=2))

    if args.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        d, _ = srw_io.downsample(data, 512)
        c = srw_io.cuts(data)
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        im = ax[0].imshow(d, origin="lower", cmap="inferno",
                          extent=[mesh["xStart"], mesh["xFin"], mesh["yStart"], mesh["yFin"]] if mesh else None)
        ax[0].set_title(proj["repr"])
        fig.colorbar(im, ax=ax[0])
        ax[1].plot(c["h"])
        ax[1].set_title("horizontal cut")
        ax[2].plot(c["v"])
        ax[2].set_title("vertical cut")
        fig.tight_layout()
        fig.savefig(args.out, dpi=120)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
