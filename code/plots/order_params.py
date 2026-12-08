"""Regenerate main-text Figs. 3 (t' = 0) and 4 (t' = -0.2) from data/.

Fig. 3: (a) E/N against L; (b) C_p(|r|) of the 16x16 states with the Delta_SC^2 plateaus;
(c) 10 Delta_SC^2 and M2_str against 1/L with weighted fits a + b/L^p.
Fig. 4: (a) E/N against L; (b) C_p(|r|) on 16x16; (c) Delta_SC^2 and (d) M2_str against 1/L, with
the two NN-GPEPS families L = 8n (dark, solid) and L = 6n (light, dashed) and the fits of
panel_c_fits.csv. The determinant backflow (ACE) C_p curve of panel (b) is not public and is not drawn.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 16,
    "legend.fontsize": 15,
    "pdf.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
COLOR = {
    "NN-fPEPS": "#eda100",
    "BCS backflow": "#2a78d6",
    "Pfaffian backflow": "#1baf7a",
    "CP-AFQMC": "#2f2f2f",
    "ACE": "#c0392b",
    "SCALE": "#e79a94",
    "HFPS": "#8dd7bc",
    "PEPS (extrapolated)": "#f6d080",
    "NN-GPEPS": "#8b4de8",
    "NN-GPEPS (L=8n)": "#6f2dbd",
    "NN-GPEPS (L=6n)": "#a875cf",
}
ANSATZES = ("NN-fPEPS", "BCS backflow", "Pfaffian backflow", "NN-GPEPS")
FAMILIES = {"NN-GPEPS (L=8n)": ("-", None), "NN-GPEPS (L=6n)": ("--", "none")}  # line style, marker face
R_MAX = 16 * np.sqrt(2) / 4  # start of the plateau region on the 16x16 lattice
XEND = 0.1  # right end of the 1/L axis
ERR_HIDE = 3e-4  # shorter error bars are not drawn
BAR = dict(capsize=4, capthick=1.3, elinewidth=1.3)
SCALE = {"Delta": 10.0, "M2": 1.0}  # panel (c) shows 10 Delta_SC^2
MARKER = {"Delta": "^", "M2": "s"}
LINE = {"Delta": ":", "M2": "--"}


def read(folder, name):
    with open(DATA / folder / name, newline="") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def draw_energy(ax, rows, sizes, xlim, ylim, label_left):
    """Panel (a): labelled reference energies, then our states."""
    for name in dict.fromkeys(r["method"] for r in rows):
        pts = sorted((r for r in rows if r["method"] == name), key=lambda r: int(r["L"]))
        L, E, c = column(pts, "L"), column(pts, "E_per_site"), COLOR[name]
        ax.plot(L, E, "-", lw=1.3, color=c, zorder=2)
        if name in ANSATZES:
            ax.plot(L, E, "o", ms=9, color=c, mec="none", zorder=3)
            continue
        err = column(pts, "E_per_site_err") if any(r["err_drawn"] == "1" for r in pts) else None
        ax.errorbar(L, E, err, fmt="o", ms=9, color=c, mec="none", capsize=3, zorder=3)
        if name == "ACE":  # identified by the determinant-backflow legend entry
            continue
        left = name in label_left
        ax.annotate(name, (L[0], E[0]), textcoords="offset points", xytext=(-9 if left else 9, 0),
                    ha="right" if left else "left", va="center", fontsize=14, color=c)
    ax.set_xlim(*xlim)
    ax.set_xticks(sizes, [rf"${n} \times {n}$" for n in sizes], fontsize=13)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(0.004))
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_xlabel("System size")
    ax.set_ylabel(r"Energy per site $E/N$")
    ax.grid(alpha=0.3)


def draw_cp(ax, folder, ylim, bcs_plateau_lw):
    """Panel (b): shell means of C_p and the Delta_SC^2 plateaus (dashed)."""
    ax.set_xlabel(r"$|r|$")
    ax.set_ylabel(r"$C_p(|r|)$")
    ax.set_xlim(-0.5, 12.0)
    ax.set_ylim(*ylim)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(alpha=0.3, which="major")
    ax.axvspan(R_MAX, 12.0, color="0.88", zorder=0)
    ax.text(11.8, 9e-2, r"$|r| \geq r_{\max}$", color="0.35", ha="right", va="top")
    shells = read(folder, "panel_b_pair_corr_shells.csv")
    for p in read(folder, "panel_b_plateaus.csv"):
        name = p["ansatz"]
        if p["plateau_drawn"] == "1":
            lw = bcs_plateau_lw if name == "BCS backflow" else 1.3
            ax.axhline(float(p["Delta_SC2"]), ls="--", lw=lw, color=COLOR[name], zorder=1)
        pts = [r for r in shells if r["ansatz"] == name]
        r, cp = column(pts, "r_abs"), column(pts, "C_p_mean")
        err = column(pts, "C_p_mean_err") if pts[0]["C_p_mean_err"] else None  # none if digitized
        pos = cp > 0  # negative values drop off the log axis
        ax.errorbar(r[pos], cp[pos], None if err is None else err[pos], fmt="o", ms=6, lw=1.2,
                    color=COLOR[name], mec="none", zorder=3)


def line_fit(L, y, err, power=1):
    """Weighted least-squares fit y = y0 + slope / L^power -> (y0, y0 error, slope, chi^2)."""
    x, w = 1 / L**power, 1 / err**2
    A = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(A.T @ (w[:, None] * A))
    p = cov @ A.T @ (w * y)
    return p[0], np.sqrt(cov[0, 0]), p[1], float((w * (A @ p - y) ** 2).sum())


def series(rows, name, key):
    """(L, y, err, error drawn) of the plotted Delta_SC^2 ("Delta") or M2_str ("M2") points."""
    pts = sorted((r for r in rows if r["ansatz"] == name and r[f"{key}_plotted"] == "1"),
                 key=lambda r: int(r["L"]))
    L = column(pts, "L")
    if key == "M2":
        return L, column(pts, "M2_str"), column(pts, "M2_str_err"), [False] * len(pts)
    drawn = [r["Delta_err_drawn"] == "1" for r in pts]
    if all(r["Delta_SC2"] for r in pts):
        return L, column(pts, "Delta_SC2"), column(pts, "Delta_SC2_err"), drawn
    D, De = column(pts, "Delta_SC"), column(pts, "Delta_SC_err")
    return L, D**2, 2 * D * De, drawn


def draw_fit(ax, rows, name, key, power):
    """Fit line and its 1/L -> 0 value, the error enlarged by sqrt(chi^2/dof) if that exceeds 1."""
    L, y, err, _ = series(rows, name, key)
    y0, y0_err, slope, chi2 = line_fit(L, y, err, power)
    if len(L) > 2:
        y0_err *= max(1.0, np.sqrt(chi2 / (len(L) - 2)))
    s, c = SCALE[key], COLOR[name]
    x = np.linspace(0.0, XEND, 2 if power == 1 else 101)
    ax.plot(x, s * (y0 + slope * x**power), LINE[key], lw=1.5, color=c, zorder=1)
    face = dict(mfc="none", mec=c, mew=1.8) if key == "M2" else dict(mec="black", mew=1.0)
    ax.errorbar([0.0], [s * y0], [s * y0_err] if s * y0_err >= ERR_HIDE else None,
                fmt=MARKER[key], ms=9, color=c, zorder=5, **BAR, **face)


def draw_points(ax, rows, name, key, zorder=3):
    """Filled triangles (Delta_SC^2) or hollow squares (M2_str) against 1/L."""
    s, c = SCALE[key], COLOR[name]
    face = dict(mfc="none", mew=1.5) if key == "M2" else dict(mec="none")
    for L, y, err, drawn in zip(*series(rows, name, key)):
        ax.errorbar(1 / L, s * y, s * err if drawn else None, fmt=MARKER[key], ms=8, color=c,
                    zorder=zorder, **BAR, **face)


def orders_tp0(ax, rows, fits):
    for name in ANSATZES:
        for key in ("Delta", "M2"):
            if (name, key) in fits:
                draw_fit(ax, rows, name, key, fits[name, key])
            draw_points(ax, rows, name, key)


def figure(folder, outdir, sizes, xlim, e_ylim, cp_ylim, bcs_plateau_lw, label_left, orders,
           legend_kw):
    fig = plt.figure(figsize=(11.5, 4.4))
    left, right, bottom, top, gap = 0.095, 0.993, 0.145, 0.885, 0.077
    w = (right - left - 2 * gap) / 3
    axes = [fig.add_axes((left + k * (w + gap), bottom, w, top - bottom)) for k in range(3)]
    draw_energy(axes[0], read(folder, "panel_a_energy.csv"), sizes, xlim, e_ylim, label_left)
    draw_cp(axes[1], folder, cp_ylim, bcs_plateau_lw)

    ax = axes[2]
    fits = {(f["ansatz"], f["observable"].split("_")[0]): int(f["fit_form"][-1])
            for f in read(folder, "panel_c_fits.csv") if f["plotted"] == "1"}
    orders(ax, read(folder, "panel_c_orders.csv"), fits)
    ax.axhline(0.0, lw=0.8, color="0.6", zorder=0)
    ax.set_xlim(-0.015, XEND)
    ax.set_ylim(-0.0015, 0.0185)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xlabel(r"$1/L$")
    ax.set_ylabel("Order parameter")
    ax.grid(alpha=0.3)

    for a, letter in zip(axes, "abc"):
        a.text(0.022, 0.975, rf"\textbf{{({letter})}}", transform=a.transAxes, ha="left", va="top",
               zorder=5)
    markers = [
        Line2D([], [], color="black", ls="none", marker="^", ms=8,
               label=r"$\Delta^2_{\mathrm{SC}} \times 10$"),
        Line2D([], [], color="black", ls="none", marker="s", ms=8, mfc="none", mew=1.5,
               label=r"$M^2_{\mathrm{str}}$"),
    ]
    ax.legend(handles=markers, **{**dict(framealpha=0.95, fontsize=14, handletextpad=0.5, labelspacing=0.4,
                                         borderpad=0.5, columnspacing=1.0), **legend_kw})
    lines = [Line2D([], [], color=COLOR[a], lw=2.2, label=a) for a in ANSATZES]
    lines.insert(1, Line2D([], [], color=COLOR["ACE"], lw=2.2, label="Determinant backflow"))
    fig.legend(handles=lines, loc="upper center", ncol=5, frameon=False, columnspacing=1.8,
               handletextpad=0.5, bbox_to_anchor=(0.5, 1.0))
    out = outdir / f"{folder}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def figure4(outdir):
    """Fig. 4: energy, 16x16 C_p, Delta_SC^2 and M2_str in one row of four panels."""
    plt.rcParams.update({"axes.labelsize": 20, "legend.fontsize": 16})
    folder = "fig4_order_params_tpm02"
    fig = plt.figure(figsize=(15.2, 5.2))
    left, right, bottom, top, gap = 0.075, 0.993, 0.18, 0.80, 0.073
    w = (right - left - 3 * gap) / 4
    a, b, c, d = [fig.add_axes((left + k * (w + gap), bottom, w, top - bottom)) for k in range(4)]

    rows = read(folder, "panel_a_energy.csv")
    for name in dict.fromkeys(r["method"] for r in rows):
        pts = sorted((r for r in rows if r["method"] == name), key=lambda r: int(r["L"]))
        L, E = column(pts, "L"), column(pts, "E_per_site")
        if name in FAMILIES:
            ls, face = FAMILIES[name]
            c0 = COLOR[name]
            a.errorbar(L, E, column(pts, "E_per_site_err"), ls=ls, marker="o", color=c0, mfc=face or c0,
                       mec=c0, mew=1.4, ms=7, lw=1.7, capsize=2, zorder=5)
            continue
        a.plot(L, E, "-o", color=COLOR[name], ms=6, lw=1.1, mec="none", zorder=2)
        if name in ("SCALE", "HFPS"):
            a.annotate(name, (L[0], E[0]), xytext=(8, 0), textcoords="offset points",
                       color=COLOR[name], va="center", fontsize=11)
    a.set(xlim=(10.5, 34), ylim=(-0.7471, -0.7345), xlabel=r"Linear size $L$",
          ylabel=r"Energy per site $E/N$")
    a.set_xticks([12, 16, 20, 24, 32])
    a.yaxis.set_major_locator(MultipleLocator(0.004))
    a.ticklabel_format(axis="y", useOffset=False)

    b.set(xlim=(-0.5, 12), ylim=(1e-5, 1e-1), yscale="log", xlabel=r"$|r|$", ylabel=r"$C_p(|r|)$")
    b.xaxis.set_major_locator(MultipleLocator(4))
    b.text(0.97, 0.96, r"$16\times16$", transform=b.transAxes, fontsize=15, ha="right", va="top")
    b.axvspan(R_MAX, 12, color="0.92", zorder=0)
    shells = read(folder, "panel_b_pair_corr_shells.csv")
    for p in read(folder, "panel_b_plateaus.csv"):
        name = p["ansatz"]
        pts = [r for r in shells if r["ansatz"] == name]
        r, cp = column(pts, "r_abs"), column(pts, "C_p_mean")
        err = column(pts, "C_p_mean_err") if pts[0]["C_p_mean_err"] else None
        pos = cp > 0
        b.errorbar(r[pos], cp[pos], None if err is None else err[pos], fmt="o", color=COLOR[name],
                   mec="none", ms=4.5, lw=0.8, zorder=4 if name in FAMILIES else 3)
        if p["plateau_drawn"] == "1":
            ls, lw = "--", 1.3 if name in FAMILIES else 1.0
            b.axhline(float(p["Delta_SC2"]), color=COLOR[name], ls=ls, lw=lw)

    orders = read(folder, "panel_c_orders.csv")
    for f in read(folder, "panel_c_fits.csv"):
        if f["plotted"] != "1":
            continue
        name, pairing = f["ansatz"], f["observable"] == "Delta_SC^2"
        ax, marker, floor = (c, "^", 3e-5) if pairing else (d, "s", 3e-4)
        power = int(f["fit_form"][-1])
        y0, slope, y0_err = float(f["intercept"]), float(f["slope"]), float(f["intercept_err_drawn"])
        if name in FAMILIES:
            ls, face = FAMILIES[name]
            x = np.linspace(0, 1 / min(int(L) for L in f["L_used"].split()), 150)
            kw = dict(mfc=face or COLOR[name], mec=COLOR[name], mew=1.3, ms=8, zorder=6)
            ax.plot(x, y0 + slope * x**power, color=COLOR[name], ls=ls, lw=1.7, zorder=2)
        else:
            x = np.linspace(0, 0.09, 101)
            kw = dict(mfc=COLOR[name] if pairing else "none", ms=6, zorder=3)
            ax.plot(x, y0 + slope * x**power, ":" if pairing else "--", color=COLOR[name], lw=1.0, alpha=0.85)
        ax.errorbar(0, y0, y0_err if y0_err >= floor else None, fmt=marker, color=COLOR[name],
                    capsize=3, lw=1, **kw)
    for row in orders:
        if row["L"] == "inf":
            continue
        name = row["ansatz"]
        for key, flag, ax, floor, marker in (("Delta_SC2", "Delta_plotted", c, 3e-5, "^"),
                                             ("M2_str", "M2_plotted", d, 3e-4, "s")):
            if row[flag] != "1":
                continue
            y, e = float(row[key]), float(row[key + "_err"])
            if name in FAMILIES:
                face = FAMILIES[name][1] or COLOR[name]
                kw = dict(mfc=face, mec=COLOR[name], mew=1.3, ms=7, zorder=5)
            else:
                kw = dict(mfc="none" if marker == "s" else COLOR[name], ms=6)
            ax.errorbar(1 / float(row["L"]), y, e if e >= floor else None, fmt=marker,
                        color=COLOR[name], capsize=3, lw=1, **kw)
    afqmc = next(r for r in orders if r["ansatz"] == "CP-AFQMC")
    c.errorbar(-0.007, float(afqmc["Delta_SC2"]), float(afqmc["Delta_SC2_err"]), fmt="^",
               color=COLOR["CP-AFQMC"], ms=6, capsize=3, lw=1)
    c.text(-0.007, 0.00043, "AFQMC", fontsize=12.5, rotation=90, ha="center", va="bottom")
    for ax in (c, d):
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set(xlim=(-0.014, 0.108), xlabel=r"$1/L$")
        ax.set_xticks([0, 0.05, 0.10])
    c.set(ylim=(-0.00015, 0.0015), ylabel=r"Pairing order $\Delta^2_{\rm SC}$")
    c.yaxis.set_major_locator(MultipleLocator(0.0005))
    c.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    d.set(ylim=(-0.0015, 0.0165), ylabel=r"Stripe order $M^2_{\rm str}$")
    d.yaxis.set_major_locator(MultipleLocator(0.005))
    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.grid(alpha=0.24, lw=0.6)
        ax.text(0.085 if ax is b else 0.025, 0.965, rf"\textbf{{({letter})}}", transform=ax.transAxes,
                va="top")
        ax.tick_params(labelsize=15)
    handles = [Line2D([], [], color=COLOR[n], lw=2, label=n) for n in ANSATZES[:3]]
    handles.append(Line2D([], [], color=COLOR["ACE"], lw=2, label="Determinant backflow"))
    handles += [Line2D([], [], color=COLOR[n], lw=1.8, ls=FAMILIES[n][0], marker="o", ms=6,
                       mfc=FAMILIES[n][1] or COLOR[n], label=n.replace("L=", "$L=").replace("n)", "n$)"))
                for n in FAMILIES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=3,
               frameon=False, columnspacing=1.5, handlelength=2.3)
    out = outdir / f"{folder}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=HERE / "output")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    figure("fig3_order_params_tp0", args.outdir, sizes=(16, 32), xlim=(8, 40),
           e_ylim=(-0.7620, -0.7492), cp_ylim=(1e-5, 1e-1), bcs_plateau_lw=2.8,
           label_left=("HFPS",), orders=orders_tp0,
           legend_kw=dict(loc="upper left", bbox_to_anchor=(0.08, 1.0), ncol=2, frameon=False))
    figure4(args.outdir)


if __name__ == "__main__":
    main()
