"""Regenerate Fig. S28 (competing 24x24 NN-GPEPS states at t' = -0.2) from data/.

(a, b) C_s(r) of the L = 8n (initialized from 16x16) and L = 6n (initialized from 12x12)
NN-GPEPS branches, on a common symmetric-log color scale; (c) shell means
of C_p on 12x12 and 24x24 with the plateau segments, against the digitized BCS backflow curves of
Rende et al.; (d) the spin structure factor S(k) of both 24x24 branches along (pi+q, pi) and
(pi, pi+q), with the 12x12 state from which the L = 6n branch was transferred.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 16,
    "axes.labelsize": 16,
    "legend.fontsize": 14,
    "pdf.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "supplement" / "figS28_gpeps_real_space_comparison"
SPIN_L12 = HERE.parents[1] / "data" / "supplement" / "tableS5_gpeps_competing" / "spin_map_L12.npz"
DARK, LIGHT, BLUE = "#6f2dbd", "#a875cf", "#2a78d6"
# state, marker, line style, marker face, color, legend label
NNGPEPS = [
    ("tpm02_L12_nngpeps", "^", "--", "white", LIGHT, r"NN-GPEPS ($L=6n$), $12\times12$"),
    ("tpm02_L24_nngpeps_init16", "o", "-", DARK, DARK, r"NN-GPEPS ($L=8n$), $24\times24$"),
    ("tpm02_L24_nngpeps_init12", "o", "--", "white", LIGHT, r"NN-GPEPS ($L=6n$), $24\times24$"),
]


def read(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=HERE / "output")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    spin = np.load(DATA / "spin_maps_L24.npz")
    shells, plateaus = read("pair_corr_shells.csv"), read("plateaus.csv")
    fig = plt.figure(figsize=(14.17, 5.2))
    inch = lambda x: x / fig.get_figwidth()  # noqa: E731
    width, bottom = inch(2.64), 0.34
    height = width * fig.get_figwidth() / fig.get_figheight()
    axes = [fig.add_axes((inch(x), bottom, inch(w), height))
            for x, w in [(0.78, 2.64), (3.74, 2.64), (8.12, 2.58)]]

    vmax = float(max(abs(spin[k + "_Cs"]).max() for k in ("init16", "init12")))
    norm = SymLogNorm(linthresh=1e-3, linscale=0.6, vmin=-vmax, vmax=vmax, base=10)
    for ax, key, title in zip(axes[:2], ("init16", "init12"),
                              (r"(a) $24\times24$, $L=8n$", r"(b) $24\times24$, $L=6n$")):
        values = np.fft.fftshift(spin[key + "_Cs"]).T  # stored axes are (rx, ry): rx horizontal
        values = np.pad(values, ((0, 1), (0, 1)), mode="wrap")
        image = ax.imshow(values, origin="lower", extent=(-12.5, 12.5, -12.5, 12.5), cmap="RdBu_r",
                          norm=norm, interpolation="nearest")
        ax.set(xlabel=r"$r_x$", xticks=[-12, -6, 0, 6, 12], yticks=[-12, -6, 0, 6, 12])
        if key == "init16":
            ax.set_ylabel(r"$r_y$")
        else:  # (b) shares the r_y axis of (a)
            ax.tick_params(labelleft=False)
        ax.set_title(title, fontsize=14, pad=8, loc="left")
        ax.tick_params(labelsize=14)
    bar = fig.colorbar(image, cax=fig.add_axes((inch(6.51), bottom, inch(0.144), height)))
    bar.ax.set_title(r"$C_s(r)$", fontsize=14, pad=8)
    bar.ax.tick_params(labelsize=12)

    ax, handles = axes[2], []
    for state, marker, ls, face, color, label in NNGPEPS:
        pts = [r for r in shells if r["state"] == state]
        x, y, e = (np.array([float(r[k]) for r in pts]) for k in ("r_abs", "C_p_mean", "C_p_mean_err"))
        ax.errorbar(x, y, e, ls=ls, marker=marker, ms=3.3, color=color, ecolor=to_rgba(color, 0.25),
                    mfc=face, mec=color, mew=0.8, lw=0.9, elinewidth=0.5, zorder=4)
        p = next(r for r in plateaus if r["state"] == state)
        ax.hlines(float(p["Delta_SC2"]), float(p["r_min"]), float(p["r_max"]), color=color, ls="--", lw=1.0,
                  zorder=2)
        handles.append(Line2D([], [], color=color, ls=ls, marker=marker, mfc=face, ms=4.5, label=label))
    for L, marker, ls in ((12, "^", "--"), (24, "s", "-")):
        pts = [r for r in shells if r["ansatz"] == "BCS backflow" and int(r["L"]) == L]
        ax.plot([float(r["r_abs"]) for r in pts], [float(r["C_p_mean"]) for r in pts], marker=marker,
                ms=2.9, mfc="white", mec=BLUE, mew=0.7, color=BLUE, ls=ls, lw=0.7, zorder=3)
        p = next(r for r in plateaus if r["ansatz"] == "BCS backflow" and int(r["L"]) == L)
        ax.hlines(float(p["Delta_SC2"]), float(p["r_min"]), float(p["r_max"]), color=BLUE, ls="--", lw=1.0,
                  zorder=2)
        handles.append(Line2D([], [], color=BLUE, ls=ls, marker=marker, mfc="white", ms=4,
                              label=rf"BCS backflow, ${L}\times{L}$"))
    ax.set(xlim=(-0.2, 17.3), ylim=(1e-5, 0.1), yscale="log", xlabel=r"$|r|$", ylabel=r"$C_p(|r|)$")
    ax.set_title("(c) Pairing correlations", fontsize=14, pad=8, loc="left")
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.tick_params(labelsize=14)
    ax.grid(alpha=0.22, lw=0.6)
    ax.legend(handles=handles, loc="upper right", fontsize=9, frameon=False, handlelength=1.5,
              handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
    # (d) S(k) = sum_r e^{ik.r} C_s(r) along (pi+q, pi) and (pi, pi+q); S(pi+q) = S(pi-q) exactly.
    # Marker shape gives the lattice size, fill and line style give the cut direction.
    gap = 0.025
    sub_h = (height - gap) / 2
    cuts = [fig.add_axes((inch(11.51), bottom + (1 - i) * (sub_h + gap), inch(2.55), sub_h)) for i in range(2)]
    gray = "0.35"
    directions = [(r"$(\pi+q,\pi)$", "-", True), (r"$(\pi,\pi+q)$", "--", False)]

    def cut_values(S):
        n = S.shape[0]
        idx = (n // 2 + np.arange(n // 2 + 1)) % n
        return np.arange(n // 2 + 1) * 2 / n, [S[idx, n // 2], S[n // 2, idx]]

    spin12 = np.load(SPIN_L12)
    for ax, key, color in zip(cuts, ("init16", "init12"), (DARK, LIGHT)):
        sweeps = spin[key + "_Cs_sweeps"]
        S_sweeps = np.real(np.fft.fft2(sweeps, axes=(1, 2)))
        S, S_err = S_sweeps.mean(0), S_sweeps.std(0, ddof=1) / np.sqrt(len(sweeps))
        q, values = cut_values(S)
        _, errors = cut_values(S_err)
        for (_, style, filled), y, e in zip(directions, values, errors):
            ax.errorbar(q, y, e, marker="o", ls=style, ms=3.8, color=color, mfc=color if filled else "white",
                        mec=color, mew=0.8, lw=0.9, elinewidth=0.5, zorder=3)
        if key == "init12":  # the 12x12 state from which the L = 6n branch was transferred
            q12, values12 = cut_values(np.real(np.fft.fft2(spin12["Cs"])))
            for (_, style, filled), y in zip(directions, values12):
                ax.plot(q12, y, marker="^", ls=style, ms=4.6, color=gray, mfc=gray if filled else "white",
                        mec=gray, mew=0.8, lw=0.7, zorder=2)
            ax.legend(handles=[Line2D([], [], color=color, marker="o", ms=4, lw=0.9, label=r"$24\times24$"),
                               Line2D([], [], color=gray, marker="^", ms=4.6, lw=0.7, label=r"$12\times12$")],
                      loc="upper right", bbox_to_anchor=(1, 0.8), fontsize=10, frameon=False, handlelength=1.6,
                      handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
        for q0 in (1 / 6, 1 / 4):
            ax.axvline(q0, color="0.55", ls=":", lw=0.8, zorder=1)
        family = 8 if key == "init16" else 6
        ax.text(0.96, 0.92, rf"$L={family}n$", transform=ax.transAxes, ha="right", va="top", fontsize=13)
        ax.set(xlim=(0, 0.5))
        ax.set_xticks([0, 1 / 6, 1 / 4, 1 / 2])
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.22, lw=0.6)
    cuts[0].set_ylim(0, 12)
    cuts[0].set_yticks([0, 4, 8, 12])
    cuts[1].set_ylim(0, 3)
    cuts[1].set_yticks([0, 1, 2, 3])
    cuts[0].tick_params(labelbottom=False)
    cuts[1].set_xticklabels(["0", r"$\frac{1}{6}$", r"$\frac{1}{4}$", r"$\frac{1}{2}$"])
    cuts[1].set_xlabel(r"$q/\pi$")
    fig.text(inch(10.96), bottom + height / 2, r"$S(k)$", rotation=90, ha="center", va="center", fontsize=16)
    cuts[0].set_title("(d) Structure factor", fontsize=14, pad=8, loc="left")
    cuts[0].legend(handles=[Line2D([], [], color="0.15", marker="o", ms=4, lw=0.9, ls=style,
                                   mfc="0.15" if filled else "white", label=label)
                            for label, style, filled in directions],
                   loc="upper left", fontsize=10, frameon=False, handlelength=1.8, handletextpad=0.4,
                   labelspacing=0.25, borderaxespad=0.3)
    out = args.outdir / "figS28_gpeps_real_space_comparison.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
