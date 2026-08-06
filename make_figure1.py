"""
Figure 1 for "Is synaptic weight a count? A relational alternative to switch models of
synaptic strength".
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-08-05
Description:
    Four panel figure. (a) distribution of measured synaptic strength across 2,096 connections;
    (b) cross-validated variance explained by each predictor set; (c) strength by cell subclass
    pair, showing that within-pair spread dominates the between-pair shift; (d) variance
    decomposition into measurement error and biology.
    Run synaptic_weight_component_sufficiency.py first to generate the inputs.
Dependencies: numpy, pandas, scipy, matplotlib
Input:  results/synapse_table.csv, results/component_sufficiency_results.json
Output: figures/figure1_component_sufficiency.png (400 dpi), .pdf (vector)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RANDOM_SEED = 42
OUT_DIR = "figures"
MIN_PAIR_N = 8
np.random.seed(RANDOM_SEED)

# Colourblind-safe palette (Wong 2011)
BLUE, ORANGE, GREEN, GREY, VERMILLION = "#0072B2", "#E69F00", "#009E73", "#999999", "#D55E00"

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
})


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    table = pd.read_csv(os.path.join("results", "synapse_table.csv"))
    with open(os.path.join("results", "component_sufficiency_results.json")) as handle:
        results = json.load(handle)

    figure, axes = plt.subplots(2, 2, figsize=(13, 10))

    # ---------- (a) distribution of synaptic strength ----------
    ax = axes[0, 0]
    log_amplitude = np.log10(table.psp_amplitude.abs().dropna().values)
    ax.hist(log_amplitude, bins=45, color=BLUE, edgecolor="white", linewidth=0.6)
    q25, q75 = np.percentile(log_amplitude, [25, 75])
    ax.axvspan(q25, q75, color=ORANGE, alpha=0.18, zorder=0)
    ax.set_xlabel("Synaptic strength, log$_{10}$ |PSP amplitude| (V)")
    ax.set_ylabel("Number of connections")
    ax.set_title("a   Measured synaptic strength (n = %d)" % len(log_amplitude), loc="left",
                 fontweight="bold")
    ax.text(0.97, 0.93, "interquartile range\nspans %.1f-fold" % (10 ** (q75 - q25)),
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GREY))

    # ---------- (b) variance explained ----------
    ax = axes[0, 1]
    entries = [
        ("Release-site count alone", results["test_A_quantal"][0]["cv_r2"], BLUE),
        ("Release probability alone", results["test_A_quantal"][1]["cv_r2"], BLUE),
        ("Cell subclass, both cells", results["test_B_components"][0]["cv_r2"], GREEN),
        ("Subclass + layer + distance", results["test_B_components"][1]["cv_r2"], GREEN),
        ("+ both cells' full ephys", results["test_B_components"][2]["cv_r2"], GREEN),
        ("Every measurable quantity*", results["test_E_ceiling"][2]["cv_r2"], GREY),
    ]
    labels = [e[0] for e in entries]
    values = [max(0.0, e[1]) for e in entries]
    colours = [e[2] for e in entries]
    positions = np.arange(len(entries))[::-1]
    ax.barh(positions, values, color=colours, edgecolor="white", height=0.68)
    for pos, value in zip(positions, values):
        ax.text(value + 0.012, pos, "%.3f" % value, va="center", fontsize=10)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("Variance in synaptic strength explained (cross-validated R$^2$)")
    ax.set_title("b   Component-level quantities explain little", loc="left", fontweight="bold")
    ax.axvline(1.0, color="black", linewidth=0.8)
    ax.text(0.50, -0.20, "*includes quantal parameters fit from the same recordings,\n"
                         "  so this bar is an inflated ceiling",
            transform=ax.transAxes, ha="center", va="top", fontsize=9, color=GREY)

    # ---------- (c) within-subclass-pair spread ----------
    ax = axes[1, 0]
    known = table[(table.pre_cre != "unknown") & (table.post_cre != "unknown")
                  & table.pre_cre.notna() & table.post_cre.notna()].copy()
    known["log_amplitude"] = np.log10(known.psp_amplitude.abs())
    known["pair"] = known.pre_cre.astype(str) + "→" + known.post_cre.astype(str)
    counts = known.pair.value_counts()
    keep = [p for p in counts.index if counts[p] >= MIN_PAIR_N][:12]
    subset = known[known.pair.isin(keep)]
    order = subset.groupby("pair").log_amplitude.median().sort_values().index.tolist()
    data = [subset.loc[subset.pair == p, "log_amplitude"].values for p in order]
    parts = ax.boxplot(data, vert=False, widths=0.62, patch_artist=True, showfliers=False,
                       medianprops=dict(color="black", linewidth=1.6))
    for patch in parts["boxes"]:
        patch.set_facecolor(GREEN)
        patch.set_alpha(0.45)
    for index, values_ in enumerate(data, start=1):
        jitter = np.random.uniform(-0.16, 0.16, size=len(values_))
        ax.plot(values_, index + jitter, "o", color=VERMILLION, markersize=2.6, alpha=0.55,
                markeredgewidth=0)
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlabel("Synaptic strength, log$_{10}$ |PSP amplitude| (V)")
    ax.set_title("c   Subclass shifts the average, not the individual", loc="left",
                 fontweight="bold")
    kruskal = results["test_C_kruskal"]
    ax.text(0.02, 0.03, "Kruskal-Wallis across subclass pairs\nH = %.1f, p = %.1e"
            % (kruskal["H"], kruskal["p"]), transform=ax.transAxes, fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GREY))

    # ---------- (d) variance decomposition ----------
    ax = axes[1, 1]
    noise = results["test_D_measurement_error"]
    measurement = 100 * noise["measurement_share_of_variance"]
    explained = 100 * max(0.0, results["test_B_components"][0]["cv_r2"])
    remainder = 100 - measurement - explained
    ax.barh([0], [measurement], color=GREY, edgecolor="white", height=0.5,
            label="Measurement error (%.1f%%)" % measurement)
    ax.barh([0], [explained], left=[measurement], color=GREEN, edgecolor="white", height=0.5,
            label="Explained by cell subclass (%.1f%%)" % explained)
    ax.barh([0], [remainder], left=[measurement + explained], color=ORANGE, edgecolor="white",
            height=0.5, label="Unexplained, and biological (%.1f%%)" % remainder)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, 1.5)
    ax.set_yticks([])
    ax.set_xlabel("Share of total variance in synaptic strength (%)")
    ax.set_title("d   The unexplained fraction is not recording noise", loc="left",
                 fontweight="bold")
    ax.legend(loc="upper center", frameon=False, ncol=1, bbox_to_anchor=(0.5, 0.92))
    ax.text(0.5, 0.06, "between-synapse SD = %.3f log$_{10}$ units;  "
                       "median per-synapse measurement SD = %.3f"
            % (noise["between_synapse_sd_log10"], noise["median_measurement_sd_log10"]),
            transform=ax.transAxes, ha="center", fontsize=9, color=GREY)

    figure.tight_layout(pad=2.2)
    png = os.path.join(OUT_DIR, "figure1_component_sufficiency.png")
    pdf = os.path.join(OUT_DIR, "figure1_component_sufficiency.pdf")
    figure.savefig(png, dpi=400, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    print("saved %s (400 dpi) and %s (vector)" % (png, pdf))


if __name__ == "__main__":
    main()
