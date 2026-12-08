"""Regenerate Fig. S27 (training curves of the two 24x24 NN-GPEPS states at t' = -0.2) from data/.

Each state's projected stage follows its own unprojected stage on one step axis; a dotted line in
the state's color marks where the projection starts. Thin lines are the per-step training energies,
thick lines running means over 25 steps, restarted at the projection.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 16,
    "axes.labelsize": 16,
    "legend.fontsize": 14,
    "pdf.fonttype": 42,
    "axes.formatter.use_mathtext": True,
})

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "supplement" / "figS27_gpeps_training_L24"
DARK, LIGHT = "#6f2dbd", "#a875cf"
# state, legend label, color, line style
STATES = [
    ("tpm02_L24_nngpeps_init16", r"$L=8n$, from $16\times16$", DARK, "-"),
    ("tpm02_L24_nngpeps_init12", r"$L=6n$, from $12\times12$", LIGHT, "--"),
]
WINDOW = 25


def running(values):
    out = np.full(len(values), np.nan)
    for i in range(WINDOW - 1, len(values)):
        out[i] = values[i - WINDOW + 1:i + 1].mean()
    return out


def load(state):
    with open(DATA / f"{state}.csv") as f:
        rows = list(csv.DictReader(f))
    return {stage: (np.array([int(r["step"]) for r in rows if r["stage"] == stage]),
                    np.array([float(r["E_per_site"]) for r in rows if r["stage"] == stage]))
            for stage in ("unprojected", "projected")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=HERE / "output")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.9, 4.0))
    for state, label, color, ls in STATES:
        stages = load(state)
        start = len(stages["unprojected"][0])
        for stage, shift in (("unprojected", 0), ("projected", start)):
            steps, energy = stages[stage]
            ax.plot(steps + shift, energy, color=color, lw=0.5, alpha=0.3, zorder=1)
            ax.plot(steps + shift, running(energy), color=color, ls=ls, lw=2.0, zorder=3)
        ax.axvline(start, color=color, ls=":", lw=1.3, zorder=2)

    ax.set(xlabel="Optimization step", ylabel=r"$E/N$", xlim=(0, 1400), ylim=(-0.7472, -0.7421))
    ax.tick_params(labelsize=14)
    ax.grid(alpha=0.22, lw=0.6)
    ax.text(480, -0.74225, "unprojected", ha="center", va="top", fontsize=14, color="0.35")
    ax.text(1215, -0.74225, "projected", ha="center", va="top", fontsize=14, color="0.35")
    handles = [Line2D([], [], color=color, ls=ls, lw=2.0, label=label) for _, label, color, ls in STATES]
    ax.legend(handles=handles, loc="lower left", frameon=False, handlelength=2.0)
    fig.tight_layout()
    out = args.outdir / "figS27_gpeps_training_L24.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
