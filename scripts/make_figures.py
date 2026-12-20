#!/usr/bin/env python3
"""Generate PNG and SVG figures from scrubbed evidence tables.

This script reads exclusively from ``evidence/*.csv`` and writes deterministic
PNG (300 DPI) and SVG charts to ``figures/``. It does not rerun training,
inference, or leaderboard scoring.

Usage:
    uv run python scripts/make_figures.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
    "panel_bg": "#F8FAFC",
    "blue": "#1D4ED8",
    "teal": "#0F766E",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "purple": "#6D28D9",
    "sky": "#0284C7",
}

PHASE_COLORS = {
    "Phase 1: Native CNNs & Softmax": "#475569",
    "Phase 2: Native Transformers & Frequency": "#0284C7",
    "Phase 3: 2x Resolution & Top-k Decoding": "#0F766E",
    "Phase 4: Distillation & Calibration": "#D97706",
    "Phase 5: Gen-3 Multi-Arch Soft-KD + RectPaste": "#1D4ED8",
}

PHASE_SHORT = {
    "Phase 1: Native CNNs & Softmax": "1. Native CNNs\n& softmax",
    "Phase 2: Native Transformers & Frequency": "2. Transformers\n& frequency",
    "Phase 3: 2x Resolution & Top-k Decoding": "3. 2x scale\n& top-k",
    "Phase 4: Distillation & Calibration": "4. Distillation &\ncalibration",
    "Phase 5: Gen-3 Multi-Arch Soft-KD + RectPaste": "5. Gen-3 joint\nmulti-arch",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.titleweight": "bold",
            "axes.titlesize": 11.8,
            "axes.labelsize": 10.0,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
            "svg.hashsalt": "surface-segmentation-figures",
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(
        out_dir / f"{stem}.svg",
        bbox_inches="tight",
        pad_inches=0.18,
        metadata={"Date": None},
    )
    plt.close(fig)


# Figure 1: Submission-ID-backed public score progression
def make_fig01(ev_dir: Path, fig_dir: Path) -> None:
    rows = read_csv(ev_dir / "public_score_progression.csv")
    verified_rows = [
        r
        for r in rows
        if r["is_probe"] != "true" and r["evidence_status"] != "INCONCLUSIVE_prose_only"
    ]

    xs = np.arange(1, len(verified_rows) + 1)
    scores = np.array([float(r["public_score"]) for r in verified_rows])
    running = np.array([float(r["running_best_verified"]) for r in verified_rows])
    is_best = np.array([r["is_new_best_verified"] == "true" for r in verified_rows])
    is_single = np.array(
        [r["is_standalone_single_model"] == "true" for r in verified_rows]
    )
    phases = [r["phase"] for r in verified_rows]

    fig, ax = plt.subplots(figsize=(12.2, 5.4))

    phase_order = list(PHASE_COLORS.keys())
    phase_spans: list[tuple[str, int, int]] = []
    for ph in phase_order:
        idxs = [i for i, p in enumerate(phases) if p == ph]
        if idxs:
            phase_spans.append((ph, idxs[0] + 1, idxs[-1] + 1))

    for k, (ph, x0, x1) in enumerate(phase_spans):
        ax.axvspan(
            x0 - 0.5,
            x1 + 0.5,
            color=PHASE_COLORS[ph],
            alpha=0.055 if k % 2 == 0 else 0.095,
            zorder=0,
        )
        ax.text(
            0.5 * (x0 + x1),
            0.794,
            PHASE_SHORT[ph],
            ha="center",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color=PHASE_COLORS[ph],
            linespacing=1.15,
        )

    ax.step(
        xs,
        running,
        where="post",
        color=PALETTE["ink"],
        linewidth=2.1,
        zorder=3,
        label="Public best envelope",
    )

    sub_mask = (~is_best) & (~is_single)
    ax.scatter(
        xs[sub_mask],
        scores[sub_mask],
        s=30,
        facecolors="#FFFFFF",
        edgecolors="#94A3B8",
        linewidths=1.1,
        zorder=4,
        label=f"Sub-peak or rejected trial (n={int(sub_mask.sum())})",
    )
    ax.scatter(
        xs[is_single],
        scores[is_single],
        s=58,
        marker="D",
        facecolors=PALETTE["purple"],
        edgecolors="#FFFFFF",
        linewidths=0.8,
        zorder=5,
        label=f"Single-checkpoint trial (n={int(is_single.sum())})",
    )

    for ph in phase_order:
        m = is_best & np.array([p == ph for p in phases])
        if m.any():
            ax.scatter(
                xs[m],
                scores[m],
                s=52,
                color=PHASE_COLORS[ph],
                edgecolors="#FFFFFF",
                linewidths=0.8,
                zorder=6,
            )

    peak_idx = int(np.argmax(scores))
    ax.scatter(
        [xs[peak_idx]],
        [scores[peak_idx]],
        s=135,
        marker="*",
        color=PALETTE["crimson"],
        edgecolors="#FFFFFF",
        linewidths=0.8,
        zorder=7,
        label="Best tested: 0.77353 (58757663)",
    )

    tag_to_idx = {r["tag"]: i for i, r in enumerate(verified_rows)}
    callouts = [
        ("B2 softmax", "B2 softmax\n0.66025", (10, 4), "left"),
        ("Five-fold B2", "5-fold B2\n0.67803", (10, -14), "left"),
        ("V2 five-fold blend", "V2 5-fold\n0.69841", (-10, 12), "right"),
        ("SegFormer blend", "SegFormer 1x\n0.72042", (8, -22), "left"),
        ("Two-family 2x blend", "2x input scale\n0.73763", (-10, 14), "right"),
        ("cand5 D1k top-k decoding", "D1k top-k\n0.75398", (-10, 14), "right"),
        ("pl_rep_5st_bayes", "Gen-1 PL + Bayes\n0.76095", (-6, 15), "right"),
        ("rel_cal_platt_fill", "Platt + hole fill\n0.76402", (-6, 15), "right"),
        (
            "single_sf2x_f0 (single model)",
            "Pre-Gen-3 single\n0.73307",
            (-14, -18),
            "right",
        ),
        (
            "gen3_convnextv2b_uper_f0_standalone",
            "Gen-3 single\n0.76178",
            (-12, -24),
            "right",
        ),
        ("gen3_w3_10m_68p88m", "Best tested\n0.77353", (-16, 14), "right"),
    ]
    for tag, label, offset, ha in callouts:
        if tag not in tag_to_idx:
            continue
        i = tag_to_idx[tag]
        ax.annotate(
            label,
            xy=(xs[i], scores[i]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.1,
            color=PALETTE["ink"],
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#FFFFFF",
                edgecolor="#CBD5E1",
                alpha=0.94,
            ),
            arrowprops=dict(
                arrowstyle="-", color="#64748B", lw=0.8, shrinkA=0, shrinkB=3
            ),
            zorder=8,
        )

    ax.set_xlim(0, len(verified_rows) + 2)
    ax.set_ylim(0.652, 0.799)
    ax.set_xlabel("80 archived public submissions (public subset size unknown)")
    ax.set_ylabel("Public score (cropped: 0.652 to 0.799)")
    ax.set_title(
        "Submission-ID-backed public score progression (0.66025 to 0.77353)",
        loc="left",
        pad=10,
    )
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, ncol=2)

    save_fig(fig, fig_dir, "fig01_public_score_progression")


# Figure 2: Two-domain prevalence shift and 1x vs 2x resolution gain
def make_fig02(ev_dir: Path, fig_dir: Path) -> None:
    dom_rows = read_csv(ev_dir / "domain_and_dataset_summary.csv")
    res_rows = read_csv(ev_dir / "resolution_1x_vs_2x.csv")

    by_key = {(r["split"], r["domain_subset"]): r for r in dom_rows}
    sev = by_key[("train", "severstal_matched")]
    oth = by_key[("train", "other_confirmed")]
    tst = by_key[("test", "all_test")]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.05, 1.22]}
    )

    cats = ["defect_a", "defect_b", "defect_c", "defect_d", "Clean strip"]
    sev_vals = [
        float(sev[f"prev_{c}"])
        for c in ("defect_a", "defect_b", "defect_c", "defect_d")
    ] + [float(sev["clean_rate"])]
    oth_vals = [
        float(oth[f"prev_{c}"])
        for c in ("defect_a", "defect_b", "defect_c", "defect_d")
    ] + [float(oth["clean_rate"])]
    tst_pred = [
        float(tst[f"prev_{c}"])
        for c in ("defect_a", "defect_b", "defect_c", "defect_d")
    ] + [np.nan]

    x = np.arange(len(cats))
    w = 0.27
    ax1.bar(
        x - w,
        [v * 100 for v in sev_vals],
        width=w,
        color="#94A3B8",
        label="Train: Severstal-matched (n=7,360)",
    )
    ax1.bar(
        x,
        [v * 100 for v in oth_vals],
        width=w,
        color=PALETTE["teal"],
        label="Train: other-confirmed (n=3,967)",
    )
    ax1.bar(
        x[:4] + w,
        [v * 100 for v in tst_pred[:4]],
        width=w,
        color=PALETTE["blue"],
        alpha=0.85,
        hatch="//",
        edgecolor="#FFFFFF",
        label="Test predicted rate (n=3,000 inputs)",
    )

    for i in range(4):
        ax1.text(
            x[i] - w,
            sev_vals[i] * 100 + 1.0,
            f"{sev_vals[i] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=PALETTE["slate"],
        )
        dy_oth = 2.8 if i == 3 else 1.0
        ax1.text(
            x[i] - (0.04 if i == 3 else 0.0),
            oth_vals[i] * 100 + dy_oth,
            f"{oth_vals[i] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=PALETTE["teal"],
            fontweight="bold",
        )
        ax1.text(
            x[i] + w + (0.04 if i == 3 else 0.0),
            tst_pred[i] * 100 + 1.0,
            f"{tst_pred[i] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=PALETTE["blue"],
        )
    ax1.text(
        x[4] - w,
        sev_vals[4] * 100 + 1.0,
        f"{sev_vals[4] * 100:.1f}%",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=PALETTE["slate"],
    )
    ax1.text(
        x[4],
        oth_vals[4] * 100 + 1.0,
        f"{oth_vals[4] * 100:.1f}%",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=PALETTE["teal"],
        fontweight="bold",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 84)
    ax1.set_ylabel("Image-level prevalence (%)")
    ax1.set_title("A. Two-domain prevalence shift", loc="left", pad=10)
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.text(
        0.02,
        0.67,
        "Ambiguous strips: 66 train, 23 test\nSeverstal in test: 0 matched",
        transform=ax1.transAxes,
        fontsize=7.8,
        color=PALETTE["slate"],
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=PALETTE["panel_bg"],
            edgecolor="#CBD5E1",
        ),
    )

    pairs = [
        ("WPFormer pvt_v2_b2", "0", "WPFormer\n(Fold 0)"),
        ("WPFormer pvt_v2_b2", "1", "WPFormer\n(Fold 1)"),
        ("SegFormer mit_b2", "0", "SegFormer B2\n(Fold 0)"),
        ("B4aug SegFormer mit_b4", "0", "MiT-B4 Aug\n(Fold 0)"),
    ]
    lookup = {(r["model"], r["fold"], r["source_subset"]): r for r in res_rows}

    y_pos = np.arange(len(pairs))
    h = 0.30
    ax2.axvline(0.0, color=PALETTE["ink"], linewidth=0.9, linestyle="-", zorder=2)

    for sub, col, lbl, dy in [
        ("other", PALETTE["blue"], "Held-out 'other' strips", +h / 2),
        ("severstal", "#94A3B8", "Held-out 'severstal' strips", -h / 2),
    ]:
        deltas, err_lo, err_hi = [], [], []
        for mod, fld, _ in pairs:
            r = lookup[(mod, fld, sub)]
            d = float(r["delta_standalone"])
            lo = float(r["delta_ci90_lo"])
            hi = float(r["delta_ci90_hi"])
            deltas.append(d)
            err_lo.append(d - lo)
            err_hi.append(hi - d)
        ax2.barh(
            y_pos + dy,
            deltas,
            height=h,
            color=col,
            alpha=0.92,
            xerr=[err_lo, err_hi],
            capsize=3.5,
            error_kw={"ecolor": PALETTE["ink"], "elinewidth": 1.0},
            label=lbl,
            zorder=3,
        )
        for yi, d, hi in zip(
            y_pos + dy, deltas, [d + e for d, e in zip(deltas, err_hi)]
        ):
            ax2.text(
                max(hi, d) + 0.0012,
                yi,
                f"{d:+.4f}",
                va="center",
                ha="left",
                fontsize=8.3,
                color=PALETTE["blue"] if sub == "other" else PALETTE["slate"],
                fontweight="bold" if sub == "other" else "normal",
            )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([p[2] for p in pairs])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.008, 0.059)
    ax2.set_xlabel("2x minus 1x local proxy delta (90% bootstrap CI)")
    ax2.set_title("B. 2x input scale gain by domain", loc="left", pad=10)
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, fig_dir, "fig02_domain_shift_and_resolution_2x")


# Figure 3: Distillation negative controls and public outcomes
def make_fig03(ev_dir: Path, fig_dir: Path) -> None:
    d_rows = read_csv(ev_dir / "distillation_gen1_gen2.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 5.5), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    def find_row(member: str, comp: str, dec: str = "Bayes") -> dict[str, str]:
        for r in d_rows:
            if (
                r["member"] == member
                and r["comparison"] == comp
                and r["decoder"] == dec
            ):
                return r
        raise KeyError((member, comp, dec))

    forest_items = [
        (
            "SF F1 raw Gen-2 vs parent (n=814)",
            find_row("sf2x_f1", "gen2_raw_vs_plain_parent"),
            PALETTE["teal"],
        ),
        (
            "SF F3 raw Gen-2 vs parent (n=775)",
            find_row("sf2x_f3", "gen2_raw_vs_plain_parent"),
            PALETTE["crimson"],
        ),
        (
            "SF F4 raw Gen-2 vs parent (n=780)",
            find_row("sf2x_f4", "gen2_raw_vs_plain_parent"),
            PALETTE["crimson"],
        ),
        (
            "B4 F2 raw Gen-2 vs parent (n=807)",
            find_row("b4aug2x_f2", "gen2_raw_vs_plain_parent"),
            PALETTE["crimson"],
        ),
        (
            "B4 F3 raw Gen-2 vs parent (n=775)",
            find_row("b4aug2x_f3", "gen2_raw_vs_plain_parent"),
            PALETTE["crimson"],
        ),
        (
            "B4 F4 raw Gen-2 vs parent (n=780)",
            find_row("b4aug2x_f4", "gen2_raw_vs_plain_parent"),
            PALETTE["muted"],
        ),
        (
            "Pooled B4 F2-F4 raw Gen-2 (n=2,362)",
            find_row("b4aug2x_f2_f3_f4_pooled", "gen2_raw_vs_plain_parent"),
            PALETTE["crimson"],
        ),
        (
            "Pooled B4 Gen-2^1.45 vs plain",
            find_row("b4aug2x_f2_f3_f4_pooled", "gen2_pow145_vs_plain_parent"),
            PALETTE["amber"],
        ),
        (
            "Pooled B4 parent^1.45 vs plain",
            find_row("b4aug2x_f2_f3_f4_pooled", "plain_parent_pow145_vs_plain_parent"),
            PALETTE["sky"],
        ),
        (
            "Pooled B4 net: Gen-2^1.45 vs parent^1.45",
            find_row("b4aug2x_f2_f3_f4_pooled", "gen2_pow145_vs_plain_parent_pow145"),
            PALETTE["ink"],
        ),
    ]

    ys = np.arange(len(forest_items))
    ax1.axvline(0.0, color=PALETTE["ink"], linewidth=1.0, linestyle="--", zorder=2)
    ax1.axhline(6.5, color="#CBD5E1", linewidth=1.0, linestyle=":", zorder=1)

    for i, (_, r, col) in enumerate(forest_items):
        d = float(r["delta"])
        lo = float(r["ci90_lo"])
        hi = float(r["ci90_hi"])
        is_net = i == len(forest_items) - 1
        ax1.errorbar(
            d,
            i,
            xerr=[[d - lo], [hi - d]],
            fmt="D" if is_net else "o",
            color=col,
            ecolor=col,
            markersize=6.5 if is_net else 5.5,
            elinewidth=2.0 if is_net else 1.4,
            capsize=3.5,
            zorder=4,
        )
        ax1.text(
            hi + 0.00035,
            i,
            f"{d:+.5f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=col,
            fontweight="bold" if is_net or i in (7, 8) else "normal",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([x[0] for x in forest_items], fontsize=8.5)
    ax1.set_ylim(11.3, -0.7)
    ax1.set_xlim(-0.0074, 0.0082)
    ax1.set_xlabel("Local held-out 'other' Bayes delta (90% bootstrap CI)")
    ax1.set_title("A. Gen-2 hard-PL matched-parent control", loc="left", pad=10)
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        -0.0070,
        10.6,
        "Matched calibration gives similar gain (+0.00285 vs +0.00274);\n"
        "no incremental student gain established (net -0.00011).",
        fontsize=7.8,
        color=PALETTE["ink"],
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="#FEF3C7",
            edgecolor="#F59E0B",
            alpha=0.95,
        ),
    )

    pub_items = [
        ("Pre-PL R3 + Haar (58415654)", 0.75641, "#64748B"),
        ("Gen-1: +1 student (58365406)", 0.75500, PALETTE["crimson"]),
        ("Gen-1: 4 students (58447489)", 0.75779, PALETTE["teal"]),
        ("Gen-1: 5st + Bayes (58450948)", 0.76095, PALETTE["teal"]),
        ("Gen-2: raw SF1 (58454742)", 0.76102, PALETTE["amber"]),
        ("Gen-2: SF1^1.45 (58454828)", 0.76082, PALETTE["crimson"]),
        ("Gen-2: half+B4cal (58463484)", 0.76053, PALETTE["crimson"]),
        ("Pre-Gen-3 teacher (58614423)", 0.76402, PALETTE["sky"]),
        ("Gen-3: 68p/88m* (58757663)", 0.77353, PALETTE["blue"]),
    ]
    yb = np.arange(len(pub_items))
    vals = [x[1] for x in pub_items]
    cols = [x[2] for x in pub_items]
    ax2.barh(yb, vals, color=cols, height=0.60, alpha=0.92, zorder=3)

    for i, (_, sc, col) in enumerate(pub_items):
        ax2.text(
            sc + 0.00035,
            i,
            f"{sc:.5f}",
            va="center",
            ha="left",
            fontsize=8.3,
            color=col if col != "#64748B" else PALETTE["slate"],
            fontweight="bold" if i in (2, 4, 7, 8) else "normal",
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in pub_items], fontsize=8.3)
    ax2.set_ylim(10.3, -0.7)
    ax2.set_xlim(0.752, 0.7798)
    ax2.set_xlabel("Public score (cropped: 0.752 to 0.7798)")
    ax2.set_title("B. Public outcomes across distillation rounds", loc="left", pad=10)
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(
        0.7526,
        9.6,
        "*Gen-3 changed Soft-KD, RectPaste, EMA, Hybrid Dice,\n"
        "and 4 architectures jointly; shares are unisolated.",
        fontsize=7.6,
        color=PALETTE["slate"],
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=PALETTE["panel_bg"],
            edgecolor="#CBD5E1",
        ),
    )

    fig.tight_layout(w_pad=2.5)
    save_fig(fig, fig_dir, "fig03_distillation_negative_and_positive")


# Figure 4: Pixel reliability calibration and decoding impact
def make_fig04(ev_dir: Path, fig_dir: Path) -> None:
    rel_rows = read_csv(ev_dir / "reliability_calibration_bins.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.20]}
    )

    ax1.plot(
        [0, 1],
        [0, 1],
        color=PALETTE["ink"],
        linestyle="--",
        linewidth=1.0,
        label="Perfect calibration (y = x)",
    )
    ax1.fill_between([0, 1], [0, 1], [0, 0], color=PALETTE["crimson"], alpha=0.04)

    class_styles = [
        ("defect_a", "defect_a (rare)", PALETTE["amber"], "o"),
        ("defect_b", "defect_b (very rare)", PALETTE["purple"], "s"),
        ("defect_c", "defect_c (frequent)", PALETTE["blue"], "^"),
        ("defect_d", "defect_d (streak)", PALETTE["teal"], "D"),
    ]
    for cls, lbl, col, mk in class_styles:
        sub = [r for r in rel_rows if r["defect_class"] == cls]
        xs = [float(r["mean_qc"]) for r in sub]
        ys = [float(r["empirical_true_p"]) for r in sub]
        ax1.plot(xs, ys, marker=mk, markersize=5.2, linewidth=1.8, color=col, label=lbl)

    ax1.annotate(
        "Overconfident pixels:\nmean q_c = 0.91 -> true p = 0.64-0.68",
        xy=(0.908, 0.658),
        xytext=(0.40, 0.14),
        fontsize=8.0,
        color=PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            alpha=0.96,
        ),
        arrowprops=dict(
            arrowstyle="->",
            color=PALETTE["crimson"],
            lw=1.1,
            connectionstyle="arc3,rad=-0.12",
        ),
    )

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean de-exclusivized probability q_c")
    ax1.set_ylabel("Empirical positive pixel fraction")
    ax1.set_title("A. Pixel reliability (F0+F1 other, n=1,605)", loc="left", pad=10)
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.2)

    pub_dec = [
        ("D1k top-k (58333138)", +0.00807, PALETTE["blue"]),
        ("Bayes + FGRU (58450948)", +0.00316, PALETTE["teal"]),
        ("Power mask cal (58468073)", +0.00148, PALETTE["teal"]),
        ("Platt + hole fill (58614423)", +0.00152, PALETTE["blue"]),
        ("Hybrid beta + Platt (58635916)", -0.00003, PALETTE["muted"]),
        ("Tighter eDice gates (58632584)", -0.00050, PALETTE["crimson"]),
        ("Gen-3 seed65 CC prune* (58757114)", -0.00101, PALETTE["crimson"]),
        ("Gen-3 seed65 + g3cal* (58757120)", -0.00115, PALETTE["crimson"]),
    ]

    yb = np.arange(len(pub_dec))
    deltas = [x[1] for x in pub_dec]
    cols = [x[2] for x in pub_dec]
    ax2.axvline(0.0, color=PALETTE["ink"], linewidth=0.95)
    ax2.barh(yb, deltas, color=cols, height=0.58, alpha=0.92, zorder=3)

    for i, (_, d, col) in enumerate(pub_dec):
        if d >= 0:
            ax2.text(
                d + 0.00018,
                i,
                f"{d:+.5f}",
                va="center",
                ha="left",
                fontsize=8.3,
                color=col,
                fontweight="bold",
            )
        else:
            ax2.text(
                d - 0.00018,
                i,
                f"{d:+.5f}",
                va="center",
                ha="right",
                fontsize=8.3,
                color=col,
                fontweight="bold",
            )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in pub_dec], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.0032, 0.0105)
    ax2.set_xlabel("Public score delta vs matched baseline")
    ax2.set_title(
        "B. Public impact of decoding and post-processing", loc="left", pad=10
    )
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(
        0.31,
        0.04,
        "*Local 5-fold gain (+0.00106) did not transfer\n"
        "publicly; lost test components are one explanation.",
        transform=ax2.transAxes,
        fontsize=7.6,
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
    )

    fig.tight_layout(w_pad=2.5)
    save_fig(fig, fig_dir, "fig04_decoding_and_reliability_calibration")


# Figure 5: Gen-3 ten-model verification and Wave-3 recipe comparison
def make_fig05(ev_dir: Path, fig_dir: Path) -> None:
    rows = read_csv(ev_dir / "gen3_models_and_blends.csv")
    standalone = [r for r in rows if r["record_type"] == "standalone_val_other"]
    pub_w3 = [
        r
        for r in rows
        if r["record_type"] == "public_blend_trial" and r["wave"] == "Wave 3"
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    fam_colors = {
        "ConvNeXtV2-Base + UPerNet": PALETTE["blue"],
        "CAFormer-M36 + UPerNet": PALETTE["teal"],
        "MiT-B5 + SegFormer": PALETTE["amber"],
        "MiT-B5 + UPerNet": PALETTE["amber"],
        "HRNet-W48 + FPN": PALETTE["muted"],
    }
    order = [
        "gen3_convnextv2b_uper_f0",
        "gen3_convnextv2b_uper_f1",
        "gen3_convnextv2b_uper_f2",
        "gen3_convnextv2b_uper_f3",
        "gen3_convnextv2b_uper_f4",
        "gen3_caformerm36_uper_f0",
        "gen3_caformerm36_uper_f1",
        "gen3_mitb5_sf_f0",
        "gen3_mitb5_uper_f1",
        "gen3_hrnetw48_fpn_f0",
    ]
    by_name = {r["name"]: r for r in standalone}
    ordered = [by_name[k] for k in order]

    y = np.arange(len(ordered))
    h = 0.36
    proxy_vals = [float(r["val_proxy_score"]) for r in ordered]
    pos_vals = [float(r["val_pos_dice"]) for r in ordered]
    cols = [fam_colors[r["architecture_family"]] for r in ordered]

    ax1.barh(
        y - h / 2,
        proxy_vals,
        height=h,
        color=cols,
        alpha=0.92,
        label="Local pair proxy (0.70 pos + 0.30 empty)",
    )
    ax1.barh(
        y + h / 2,
        pos_vals,
        height=h,
        color=cols,
        alpha=0.40,
        hatch="///",
        edgecolor="#FFFFFF",
        label="Local positive-pair Dice",
    )

    cnx_mean = float(
        np.mean(
            [
                float(by_name[f"gen3_convnextv2b_uper_f{k}"]["val_proxy_score"])
                for k in range(5)
            ]
        )
    )
    ax1.axvline(cnx_mean, color=PALETTE["blue"], linestyle=":", linewidth=1.25)
    ax1.text(
        cnx_mean,
        -0.78,
        f"CNX-B 5-fold mean: {cnx_mean:.5f}",
        fontsize=7.9,
        color=PALETTE["blue"],
        fontweight="bold",
        ha="center",
        va="bottom",
    )

    labels = [
        "ConvNeXtV2-B UPer F0 (n=791)",
        "ConvNeXtV2-B UPer F1 (n=814)",
        "ConvNeXtV2-B UPer F2 (n=807)",
        "ConvNeXtV2-B UPer F3 (n=775)",
        "ConvNeXtV2-B UPer F4 (n=780)",
        "CAFormer-M36 UPer F0 (n=791)",
        "CAFormer-M36 UPer F1 (n=814)",
        "MiT-B5 SegFormer F0 (n=791)",
        "MiT-B5 UPerNet F1 (n=814)",
        "HRNet-W48 FPN F0 (n=791)",
    ]
    for i, (pv, pd) in enumerate(zip(proxy_vals, pos_vals)):
        ax1.text(
            pv + 0.0014,
            i - h / 2,
            f"{pv:.5f}",
            va="center",
            ha="left",
            fontsize=7.9,
            color=PALETTE["ink"],
            fontweight="bold",
        )
        ax1.text(
            pd + 0.0014,
            i + h / 2,
            f"{pd:.5f}",
            va="center",
            ha="left",
            fontsize=7.5,
            color=PALETTE["slate"],
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_ylim(10.0, -1.25)
    ax1.set_xlim(0.675, 0.797)
    ax1.set_xlabel("Local held-out 'other' score (cropped: 0.675 to 0.797)")
    ax1.set_title("A. Gen-3 checkpoints on held-out 'other'", loc="left", pad=28)
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.7, frameon=True
    )

    # Panel B: Categorical comparison of tested Wave-3 10-model recipes
    # (presence share, mask share, and family weights varied jointly; do not draw a 1D line)
    w3_by_name = {r["name"]: r for r in pub_w3}
    recipe_specs = [
        (
            "gen3_w3_10m_68p88m",
            "68p/88m [best tested]\n(48/32/20, ref 58757663)",
            PALETTE["crimson"],
        ),
        ("gen3_w3_10m_72p95m", "72p/95m\n(50/32/18, ref 58757677)", PALETTE["blue"]),
        ("gen3_w3_10m_75p90m", "75p/90m\n(48/32/20, ref 58736287)", PALETTE["blue"]),
        ("gen3_w3_10m_62p85m", "62p/85m\n(48/32/20, ref 58757835)", PALETTE["sky"]),
        ("gen3_w3_10m_85p95m", "85p/95m\n(48/32/20, ref 58736315)", PALETTE["sky"]),
        (
            "gen3_w3_10m_100g3",
            "100% pure Gen-3\n(no old base, ref 58736320)",
            PALETTE["muted"],
        ),
    ]

    yb = np.arange(len(recipe_specs))
    scores_b = [float(w3_by_name[k]["public_score"]) for k, _, _ in recipe_specs]
    cols_b = [c for _, _, c in recipe_specs]

    ax2.axvline(
        0.76402,
        color=PALETTE["muted"],
        linestyle="--",
        linewidth=1.1,
        label="Pre-Gen-3 teacher: 0.76402",
    )
    ax2.barh(yb, scores_b, height=0.56, color=cols_b, alpha=0.92, zorder=3)

    for i, sc in enumerate(scores_b):
        ax2.text(
            sc + 0.00022,
            i,
            f"{sc:.5f}",
            va="center",
            ha="left",
            fontsize=8.3,
            color=cols_b[i] if i == 0 else PALETTE["ink"],
            fontweight="bold" if i in (0, 5) else "normal",
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for _, lbl, _ in recipe_specs], fontsize=8.2)
    ax2.set_ylim(7.1, -0.7)
    ax2.set_xlim(0.763, 0.7766)
    ax2.set_xlabel("Public score (cropped: 0.763 to 0.7766)")
    ax2.set_title("B. Tested Wave-3 10-model recipes", loc="left", pad=28)
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=8.0, frameon=True)
    ax2.text(
        0.7634,
        6.45,
        "Best tested recipe (68p/88m) scored +0.00313 above pure Gen-3;\n"
        "presence share, mask share, and family weights varied jointly.",
        fontsize=7.6,
        color=PALETTE["slate"],
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=PALETTE["panel_bg"],
            edgecolor="#CBD5E1",
        ),
    )

    fig.tight_layout(w_pad=2.5)
    save_fig(fig, fig_dir, "fig05_gen3_models_and_blend_peak")


def make_fig06(ev_dir: Path, fig_dir: Path) -> None:
    rows = read_csv(ev_dir / "strategy_gains.csv")
    groups = [
        (
            "Largest adjacent best-score increases",
            [r for r in rows if r["comparison_kind"] == "adjacent_best"][:5],
        ),
        (
            "Selected research phases",
            [r for r in rows if r["comparison_kind"] == "research_phase"],
        ),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.4))
    for ax, (title, group) in zip(axes, groups):
        values = [float(r["delta"]) for r in group]
        positions = np.arange(len(group))
        colors = [PALETTE["blue"]] + [PALETTE["teal"]] * (len(group) - 1)
        ax.barh(positions, values, color=colors, height=0.55)
        ax.set_yticks(positions, [r["change"] for r in group], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.30)
        for i, value in enumerate(values):
            ax.text(
                value + 0.00045,
                i,
                f"+{value:.5f}",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlabel("Recorded public-score increase")
        ax.set_title(title, loc="left", pad=14)
        ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.40, right=0.94, top=0.94, bottom=0.13, hspace=0.65)
    fig.text(
        0.04,
        0.035,
        "Source: evidence/strategy_gains.csv. Phase comparisons aggregate multiple changes and overlap the transitions.\nArchived public subset scores; adaptive selection, no seed replication or isolated causal attribution.",
        fontsize=8,
        color=PALETTE["muted"],
        va="bottom",
    )
    save_fig(fig, fig_dir, "fig06_strategy_gains")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate research figures from scrubbed evidence tables."
    )
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--evidence-dir", type=Path, default=repo_root / "evidence")
    parser.add_argument("--figures-dir", type=Path, default=repo_root / "figures")
    args = parser.parse_args()

    apply_style()
    make_fig01(args.evidence_dir, args.figures_dir)
    make_fig02(args.evidence_dir, args.figures_dir)
    make_fig03(args.evidence_dir, args.figures_dir)
    make_fig04(args.evidence_dir, args.figures_dir)
    make_fig05(args.evidence_dir, args.figures_dir)
    make_fig06(args.evidence_dir, args.figures_dir)

    produced = sorted(args.figures_dir.glob("fig*.*"))
    print(f"Generated {len(produced)} figure files in {args.figures_dir}:")
    for p in produced:
        print(f"  {p.name:48s} {p.stat().st_size:8d} B")


if __name__ == "__main__":
    main()
