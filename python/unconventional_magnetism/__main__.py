"""Command line: ``python -m unconventional_magnetism [fig1b fig2 fig3] [--outdir DIR]``."""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")

from . import figures  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figs", nargs="*", metavar="{fig1b,fig2,fig3}",
                   help="figures to make (default: all)")
    p.add_argument("--outdir", default=".", help="where to write the PNG files")
    p.add_argument("--np2", type=int, default=100, help="lattice half-size for Fig. 2 panel 3")
    p.add_argument("--np3", type=int, default=50, help="lattice half-size for Fig. 3")
    args = p.parse_args()
    args.figs = args.figs or ["fig1b", "fig2", "fig3"]
    bad = [f for f in args.figs if f not in ("fig1b", "fig2", "fig3")]
    if bad:
        p.error(f"unknown figure(s): {bad}")
    os.makedirs(args.outdir, exist_ok=True)

    jobs = {
        "fig1b": lambda: figures.make_fig1b(args.outdir),
        "fig2": lambda: figures.make_fig2(args.outdir, Np=args.np2),
        "fig3": lambda: figures.make_fig3(args.outdir, Np=args.np3),
    }
    for name in args.figs:
        t0 = time.time()
        print(f"Running {name} ...")
        jobs[name]()
        print(f"  done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
