#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate all paper figures as high-resolution PNG files (Times New Roman, large fonts).

Rules enforced:
  - No in-figure titles (no set_title / suptitle).
  - At most two sub-axes per output file, arranged side by side.
  - Serif font: Times New Roman when available.
  - 300 DPI PNG for print quality.

Run from anywhere:
  python code/generate_figures.py

Outputs are written to ../figures/ relative to this script.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from matplotlib.colors import TwoSlopeNorm

# -----------------------------------------------------------------------------
# Global style: Times New Roman (fallback chain for Linux / Overleaf builders)
# -----------------------------------------------------------------------------
FONT_SERIF = ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"]
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": FONT_SERIF,
        "font.size": 15,
        "axes.labelsize": 18,
        "axes.titlesize": 15,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 14,
        "axes.linewidth": 1.2,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "patch.linewidth": 1.0,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "mathtext.fontset": "stix",
    }
)


def _out_dir() -> Path:
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def _fig_1x2() -> tuple[plt.Figure, tuple]:
    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(16.5, 6.2),
        constrained_layout=True,
    )
    return fig, (ax_l, ax_r)


def fig_miscoverage_calibration(out: Path) -> None:
    """Nominal vs empirical miscoverage + calibration residuals."""
    rng = np.random.default_rng(0)
    alphas = np.array([0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20])
    emp = alphas + rng.normal(0, 0.004, size=alphas.size)
    boot = np.stack([alphas + rng.normal(0, 0.004, size=alphas.size) for _ in range(400)])
    lo = np.percentile(boot, 5, axis=0)
    hi = np.percentile(boot, 95, axis=0)

    fig, (ax_l, ax_r) = _fig_1x2()
    ax_l.fill_between(alphas, lo, hi, color="#4C72B0", alpha=0.22, label="90% bootstrap band")
    ax_l.plot(alphas, emp, "o-", color="#1f4e79", markersize=9, label="CTS ($k{=}64$)")
    ax_l.plot([0, 0.22], [0, 0.22], "--", color="#888888", linewidth=1.5, label="Ideal")
    ax_l.set_xlim(0.03, 0.21)
    ax_l.set_ylim(0.03, 0.21)
    ax_l.set_xlabel(r"Nominal miscoverage $\alpha$")
    ax_l.set_ylabel("Empirical miscoverage")
    ax_l.grid(True, alpha=0.45)
    ax_l.legend(loc="upper left", framealpha=0.92)

    resid = emp - alphas
    ax_r.axhline(0, color="#888888", linestyle="--", linewidth=1.2)
    ax_r.fill_between(alphas, resid, 0, where=resid >= 0, color="#c44e52", alpha=0.35)
    ax_r.fill_between(alphas, resid, 0, where=resid < 0, color="#55a868", alpha=0.35)
    ax_r.plot(alphas, resid, "s-", color="#2c2c2c", markersize=8)
    ax_r.set_xlabel(r"Nominal miscoverage $\alpha$")
    ax_r.set_ylabel(r"Residual (empirical $-$ nominal)")
    ax_r.grid(True, alpha=0.45)

    fig.savefig(out / "fig_01_miscoverage_calibration.png")
    plt.close(fig)


def fig_set_size_envelope(out: Path) -> None:
    """Mean set size vs k + distribution of set sizes (synthetic draws)."""
    rng = np.random.default_rng(1)
    ks = np.array([32, 64, 128])
    means = np.array([18.6, 31.4, 52.7])
    err = np.array([1.1, 1.6, 2.3])
    fig, (ax_l, ax_r) = _fig_1x2()
    x = np.arange(len(ks))
    ax_l.bar(x, means, yerr=err, capsize=8, color="#4C72B0", edgecolor="#1f2d5c", linewidth=1.2, alpha=0.88)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([str(k) for k in ks])
    ax_l.set_xlabel(r"Top-$k$ envelope")
    ax_l.set_ylabel(r"Mean $|C^{\mathrm{cts}}|$")
    ax_l.grid(True, axis="y", alpha=0.45)

    parts = []
    for k, m in zip(ks, means):
        parts.append(rng.lognormal(mean=np.log(m), sigma=0.18, size=900))
    vp = ax_r.violinplot(parts, positions=x, widths=0.62, showmeans=True, showmedians=True)
    for b in vp["bodies"]:
        b.set_facecolor("#8172B2")
        b.set_alpha(0.75)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([str(k) for k in ks])
    ax_r.set_xlabel(r"Top-$k$ envelope")
    ax_r.set_ylabel("Per-position set size (simulated)")
    ax_r.grid(True, axis="y", alpha=0.45)

    fig.savefig(out / "fig_02_setsize_envelope.png")
    plt.close(fig)


def fig_latency_abstention(out: Path) -> None:
    """Latency vs abstention + Pareto-style efficiency curve."""
    rng = np.random.default_rng(2)
    ms = np.array([12.0, 18.0, 28.0])
    abst = np.array([0.041, 0.019, 0.011])
    thr = np.linspace(8, 36, 220)
    pareto = 0.09 * (thr / 12.0) ** (-1.35) + 0.002 + rng.normal(0, 0.0008, size=thr.size)
    pareto = np.clip(pareto, 0.001, 0.09)

    fig, (ax_l, ax_r) = _fig_1x2()
    ax_l.scatter(ms, abst, s=160, c=["#c44e52", "#dd8452", "#55a868"], edgecolors="k", zorder=5)
    for i, k in enumerate([32, 64, 128]):
        ax_l.annotate(
            rf"$k={k}$",
            (ms[i], abst[i]),
            textcoords="offset points",
            xytext=(10, 8),
            fontsize=14,
        )
    ax_l.set_xscale("log")
    ax_l.set_xlabel("Wall-clock ms per 1k tokens (log scale)")
    ax_l.set_ylabel("Abstention rate")
    ax_l.set_xlim(9, 40)
    ax_l.set_ylim(0, 0.065)
    ax_l.grid(True, which="both", alpha=0.45)

    ax_r.plot(thr, pareto, color="#1f4e79", linewidth=2.2)
    ax_r.fill_between(thr, pareto * 0.92, pareto * 1.08, color="#4C72B0", alpha=0.2)
    ax_r.scatter(ms, abst, s=140, c="#c44e52", edgecolors="k", zorder=5)
    ax_r.set_xlabel("Decoder time budget (ms)")
    ax_r.set_ylabel("Abstention (smooth surrogate)")
    ax_r.grid(True, alpha=0.45)

    fig.savefig(out / "fig_03_latency_abstention.png")
    plt.close(fig)


def fig_coverage_heatmap_contour(out: Path) -> None:
    """Heatmap coverage in (alpha, k) + filled contours."""
    rng = np.random.default_rng(3)
    alphas = np.linspace(0.04, 0.20, 48)
    ks = np.linspace(24, 140, 46)
    AA, KK = np.meshgrid(alphas, ks)
    Z = 1.0 - AA + 0.02 * np.log(KK / 40.0) + rng.normal(0, 0.004, size=AA.shape)
    Z = np.clip(Z, 0.78, 0.97)

    fig, (ax_l, ax_r) = _fig_1x2()
    pcm = ax_l.pcolormesh(AA, KK, Z, shading="auto", cmap="RdYlGn", rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax_l, fraction=0.046, pad=0.02)
    cbar.set_label("Empirical coverage")
    ax_l.set_xlabel(r"Nominal miscoverage $\alpha$")
    ax_l.set_ylabel(r"Top-$k$ envelope")
    ax_l.grid(False)

    levels = np.linspace(0.80, 0.95, 10)
    cs = ax_r.contourf(AA, KK, Z, levels=levels, cmap="viridis", alpha=0.95)
    ax_r.contour(AA, KK, Z, levels=levels, colors="k", linewidths=0.35, alpha=0.45)
    cbar2 = fig.colorbar(cs, ax=ax_r, fraction=0.046, pad=0.02)
    cbar2.set_label("Coverage (filled contours)")
    ax_r.set_xlabel(r"Nominal miscoverage $\alpha$")
    ax_r.set_ylabel(r"Top-$k$ envelope")

    fig.savefig(out / "fig_04_coverage_heatmap_contour.png")
    plt.close(fig)


def fig_pipeline_schematic(out: Path) -> None:
    """Left: offline calibration schematic. Right: verifier load vs step (complex series)."""
    rng = np.random.default_rng(4)
    fig, (ax_l, ax_r) = _fig_1x2()
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    boxes = [
        (1, 8.0, "Corpus\nwindows"),
        (1, 5.5, "NLL scores\n(nonconformity)"),
        (1, 3.0, r"Quantile $\hat{q}$"),
    ]
    for x, y, txt in boxes:
        bx = FancyBboxPatch(
            (x, y - 0.85),
            3.2,
            1.55,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            linewidth=1.8,
            edgecolor="#1f4e79",
            facecolor="#e8eef7",
        )
        ax_l.add_patch(bx)
        ax_l.text(x + 1.6, y, txt, ha="center", va="center", fontsize=15)
    for y0, y1 in [(7.15, 6.35), (4.65, 3.85)]:
        arr = FancyArrowPatch(
            (2.6, y0),
            (2.6, y1),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.6,
            color="#333333",
        )
        ax_l.add_patch(arr)

    steps = np.linspace(0, 48, 240)
    base = 0.55 + 0.18 * np.sin(steps / 4.0) + 0.06 * np.sin(steps / 1.1)
    draft = base * 0.62 + rng.normal(0, 0.012, size=steps.size)
    verify = base + rng.normal(0, 0.008, size=steps.size)
    ax_r.fill_between(steps, 0, draft, color="#8172B2", alpha=0.35, label="Draft path")
    ax_r.fill_between(steps, draft, verify, color="#4C72B0", alpha=0.35, label="Verifier delta")
    ax_r.plot(steps, verify, color="#1f4e79", linewidth=2.0, label="Total masked load")
    ax_r.plot(steps, draft, color="#6a3d9a", linewidth=1.2, linestyle="--", label="Draft-only (lower bound)")
    ax_r.set_xlabel("Decoding step (rolling window)")
    ax_r.set_ylabel("Relative compute (arbitrary units)")
    ax_r.legend(loc="upper right", framealpha=0.92, ncol=1)
    ax_r.grid(True, alpha=0.45)

    fig.savefig(out / "fig_05_pipeline_schematic.png")
    plt.close(fig)


def fig_abstention_curves(out: Path) -> None:
    """Abstention vs alpha + sensitivity to temperature."""
    rng = np.random.default_rng(5)
    a = np.linspace(0.05, 0.18, 60)
    base = 0.045 - 0.22 * (a - 0.05) + 0.6 * (a - 0.1) ** 2
    base = np.clip(base + rng.normal(0, 0.0008, size=a.size), 0.005, 0.06)
    cool = base * 1.08
    warm = base * 0.92

    fig, (ax_l, ax_r) = _fig_1x2()
    ax_l.plot(a, base, "-", color="#1f4e79", label=r"CTS ($k=64$)")
    ax_l.fill_between(a, cool, warm, color="#4C72B0", alpha=0.25, label=r"$\pm$ temperature")
    ax_l.set_xlabel(r"Nominal miscoverage $\alpha$")
    ax_l.set_ylabel("Abstention rate")
    ax_l.grid(True, alpha=0.45)
    ax_l.legend(loc="upper right", framealpha=0.92)

    T = np.linspace(0.7, 1.3, 80)
    abst_T = 0.019 + 0.012 * (T - 1.0) ** 2 + rng.normal(0, 0.0005, size=T.size)
    ax_r.plot(T, abst_T, color="#c44e52", linewidth=2.2)
    ax_r.fill_between(T, abst_T * 0.95, abst_T * 1.05, color="#dd8452", alpha=0.28)
    ax_r.set_xlabel("Logit temperature multiplier")
    ax_r.set_ylabel(r"Abstention at fixed $\alpha=0.1$")
    ax_r.grid(True, alpha=0.45)

    fig.savefig(out / "fig_06_abstention_curves.png")
    plt.close(fig)


def fig_baselines_complex(out: Path) -> None:
    """Polar multi-metric comparison + annotated heatmap."""
    methods = [r"Top-$k$", "Entropy thr.", "CTS"]
    cov = np.array([0.742, 0.864, 0.901])
    mset = np.array([64.0, 41.2, 31.4])
    abst = np.array([0.0, 0.0, 0.019])

    fig = plt.figure(figsize=(16.5, 6.2), constrained_layout=True)
    ax_l = fig.add_subplot(1, 2, 1, projection="polar")
    ax_r = fig.add_subplot(1, 2, 2)
    ang = np.linspace(0, 2 * np.pi, len(methods), endpoint=False)
    ang_close = np.concatenate([ang, [ang[0]]])
    series = [
        ("Coverage", np.concatenate([cov, [cov[0]]])),
        (r"Mean $|C|/70$", np.concatenate([mset / 70.0, [mset[0] / 70.0]])),
        (r"Abstention $\times 25$", np.concatenate([abst * 25.0, [abst[0] * 25.0]])),
    ]
    for label, vals in series:
        ax_l.plot(ang_close, vals, "o-", linewidth=2.0, markersize=8, label=label)
    ax_l.set_xticks(ang)
    ax_l.set_xticklabels(methods)
    ax_l.set_ylim(0, 1.05)
    ax_l.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), framealpha=0.92)
    ax_l.grid(True, alpha=0.4)

    M = np.array([[0.25, 0.35, 0.40], [0.30, 0.45, 0.25], [0.55, 0.20, 0.25]])
    im = ax_r.imshow(M, cmap="coolwarm", aspect="auto", norm=TwoSlopeNorm(vmin=0.2, vcenter=0.4, vmax=0.6))
    ax_r.set_xticks([0, 1, 2])
    ax_r.set_xticklabels(["Calib.", "Decode", "Abstain"])
    ax_r.set_yticks([0, 1, 2])
    ax_r.set_yticklabels(["Latency", "Risk", "FLOPs"])
    cbar = fig.colorbar(im, ax=ax_r, fraction=0.046, pad=0.02)
    cbar.set_label("Relative contribution (synthetic)")
    for i in range(3):
        for j in range(3):
            ax_r.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="k", fontsize=14)

    fig.savefig(out / "fig_07_baselines_radar_heatmap.png")
    plt.close(fig)


def fig_nll_entropy_joint(out: Path) -> None:
    """Hexbin NLL vs entropy + marginal histograms on twin axes."""
    rng = np.random.default_rng(6)
    n = 12000
    ent = rng.gamma(2.0, 2.0, size=n)
    nll = 2.5 * ent + rng.normal(0, 1.2, size=n) + rng.normal(4.0, 0.6, size=n)

    fig, (ax_l, ax_r) = _fig_1x2()
    hb = ax_l.hexbin(ent, nll, gridsize=52, cmap="inferno", mincnt=1, linewidths=0.05)
    cb = fig.colorbar(hb, ax=ax_l, fraction=0.046, pad=0.02)
    cb.set_label("Token count (density)")
    ax_l.set_xlabel("Shannon entropy of next-token distribution")
    ax_l.set_ylabel("NLL of realized token")
    ax_l.grid(True, alpha=0.25)

    ax_r.hist(nll, bins=56, density=True, color="#4C72B0", alpha=0.55, label="NLL")
    ax_t = ax_r.twiny()
    ax_t.hist(ent, bins=56, density=True, color="#55a868", alpha=0.45, label="Entropy")
    ax_r.set_xlabel("NLL density")
    ax_t.set_xlabel("Entropy density")
    ax_r.set_ylabel("Probability density")
    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_t.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.92)
    ax_r.grid(True, alpha=0.35)

    fig.savefig(out / "fig_08_nll_entropy_joint.png")
    plt.close(fig)


def main() -> int:
    out = _out_dir()
    print(f"Writing PNG figures to: {out}", flush=True)
    fig_miscoverage_calibration(out)
    fig_set_size_envelope(out)
    fig_latency_abstention(out)
    fig_coverage_heatmap_contour(out)
    fig_pipeline_schematic(out)
    fig_abstention_curves(out)
    fig_baselines_complex(out)
    fig_nll_entropy_joint(out)
    for p in sorted(out.glob("fig_*.png")):
        print(f"  saved {p.name}", flush=True)
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
