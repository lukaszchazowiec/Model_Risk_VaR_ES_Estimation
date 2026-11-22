import os

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

CSV = "results/wyniki_symulacji.csv"
OUT_DIR = "results/figures"
WORLDS = ["baza", "jak WIG20", "jak S&P 500", "skew-t (baza)"]
METHODS = ["parametric", "residual", "bayesian"]
MODES = {"theoretical": "-", "empirical": "--"}          # styl linii wg kwantyla
COLORS = {"parametric": "tab:blue", "residual": "tab:orange", "bayesian": "tab:green"}
N_TICKS = [250, 500, 1000, 2500, 4000]
Y_TICKS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]                 # podpisy osi y dla szerokosci wzglednej

df = pd.read_csv(CSV, sep=";", decimal=",")
df = df[df["code_version"] == "nowy"]    # tylko nowy kod: 3 metody, 2 kwantyle, szerokosci


def draw_lines(ax, data, column):
    """Szesc linii: kolor = metoda, styl = kwantyl (ciagla teoretyczny, przerywana empiryczny)."""
    for method in METHODS:
        for mode, style in MODES.items():
            s = data[(data["method"] == method) & (data["quantile"] == mode)].sort_values("N")
            ax.plot(s["N"], s[column], style, marker="o", markersize=4,
                    color=COLORS[method], label=f"{method}, {mode}")


def format_n_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(N_TICKS)
    ax.set_xticklabels(N_TICKS)
    ax.minorticks_off()
    ax.grid(alpha=0.3)


def plot_coverage():
    fig, axes = plt.subplots(len(WORLDS), 2, figsize=(11, 12), sharey="row")
    for i, world in enumerate(WORLDS):
        for j, measure in enumerate(["VAR", "ES"]):
            ax = axes[i, j]
            data = df[(df["world"] == world) & (df["measure"] == measure)]
            draw_lines(ax, data, "coverage")
            n = data["n_paths"].min()  # liczba zbieznych sciezek w tym panelu
            half = 1.96 * np.sqrt(0.95 * 0.05 / n)
            ax.axhspan(0.95 - half, 0.95 + half, color="gray", alpha=0.15, zorder=0,
                       label="nominal ±1.96·SE" if (i == 0 and j == 0) else None)
            ax.axhline(0.95, color="black", linestyle=":", linewidth=1)   # poziom nominalny
            format_n_axis(ax)
            ax.set_title(f"{world} - {measure}", fontsize=10)
            if j == 0:
                ax.set_ylabel("coverage")
            if i == len(WORLDS) - 1:
                ax.set_xlabel("N")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT_DIR}/coverage_vs_N.png", dpi=150)


def plot_width(worlds=("baza",), filename="rel_width_vs_N.png"):
    nrows = len(worlds)
    height = 4.8 if nrows == 1 else 3.0 * nrows + 0.8
    fig, axes = plt.subplots(nrows, 2, figsize=(11, height), sharey=True, squeeze=False)

    for i, world in enumerate(worlds):
        for j, measure in enumerate(["VAR", "ES"]):
            ax = axes[i, j]
            data = df[(df["world"] == world) & (df["measure"] == measure)]
            draw_lines(ax, data, "mean_rel_width")

            # linia odniesienia ~ 1/sqrt(N), zaczepiona w najwiekszym N panelu
            # (bootstrap parametryczny, kwantyl teoretyczny)
            nmax = data["N"].max()
            base = data[(data["method"] == "parametric") & (data["quantile"] == "theoretical")
                        & (data["N"] == nmax)]["mean_rel_width"].iloc[0]
            ns = sorted(data["N"].unique())
            ax.plot(ns, [base * (nmax / n) ** 0.5 for n in ns], color="gray",
                    linestyle=":", label="~ 1/sqrt(N)")

            ax.set_yscale("log")
            format_n_axis(ax)
            ax.set_yticks(Y_TICKS)
            ax.set_yticklabels(Y_TICKS)
            ax.set_ylim(0.09, 1.1)
            ax.set_title(f"{world} - {measure}", fontsize=10)
            if j == 0:
                ax.set_ylabel("mean relative width of the 95% CI")
            if i == nrows - 1:
                ax.set_xlabel("N")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1 if nrows == 1 else 0.06, 1, 1))
    fig.savefig(f"{OUT_DIR}/{filename}", dpi=150)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_coverage()
    plot_width(("baza",), "rel_width_vs_N.png")
    plot_width(WORLDS, "rel_width_vs_N_all.png")
    print(f"Zapisano wykresy w {OUT_DIR}")