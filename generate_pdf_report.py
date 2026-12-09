"""Generate a comprehensive multi-page PDF report for Coronary Wall Extraction."""

from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import PILOT_QA_DIR, REPORTS_DIR, WALL_MASK_DIR


OUT_PDF = os.path.join(REPORTS_DIR, "Coronary_Wall_Extraction_Final_Report.pdf")


def _add_footer(fig: plt.Figure, page_num: int, total_pages: int) -> None:
    fig.text(
        0.04,
        0.015,
        "Coronary Wall Mask Extraction Pipeline (ImageCAS + ImageCAS-X + CCTA)",
        fontsize=8,
        color="#64748b",
    )
    fig.text(
        0.96,
        0.015,
        f"Page {page_num} of {total_pages}",
        fontsize=8,
        color="#64748b",
        ha="right",
    )


def _page1_executive_summary(pdf: PdfPages, df: pd.DataFrame, total_pages: int) -> None:
    fig = plt.figure(figsize=(11.69, 8.27), dpi=150)  # A4 landscape
    fig.patch.set_facecolor("white")

    # Header banner
    ax_bg = fig.add_axes([0, 0.87, 1, 0.13])
    ax_bg.set_axis_off()
    ax_bg.add_patch(patches.Rectangle((0, 0), 1, 1, facecolor="#0f172a"))
    ax_bg.text(
        0.04,
        0.62,
        "Coronary Artery Wall Extraction: Methodology & Cohort Validation Report",
        fontsize=18,
        fontweight="bold",
        color="white",
    )
    ax_bg.text(
        0.04,
        0.24,
        "Hollow-Tube Vessel Wall Derivation via Multi-Modal Mask Fusion (ImageCAS + ImageCAS-X + CCTA)  |  N = 796 Paired Cases",
        fontsize=10.5,
        color="#cbd5e1",
    )

    # KPI Cards
    n_tot = len(df)
    n_pass = int(df["validation_passed"].sum())
    kpis = [
        ("Matched Cases", f"{n_tot}", "4 ICASX IDs missing CT", "#1e40af"),
        ("Validation Pass", f"{n_pass}/{n_tot} ({100*n_pass/n_tot:.1f}%)", "3 flagged for review", "#15803d"),
        ("Median Thickness", f"{df['thickness_median_mm'].median():.2f} mm", f"P95: {df['thickness_p95_mm'].median():.2f} mm", "#0f766e"),
        ("Wall Median HU", f"{df['wall_hu_median'].median():.0f} HU", f"Contrast blur: {100*df['contrast_hu_fraction'].median():.1f}%", "#7c2d12"),
        ("Ring Completeness", f"{df['ring_completeness_mean'].median():.3f}", "12-sector cross-section", "#6d28d9"),
        ("Plaque Burden", f"{df['volumetric_plaque_burden'].median():.3f}", f"CS mean: {df['cs_plaque_burden_mean'].median():.3f}", "#b91c1c"),
    ]
    card_w = 0.145
    gap = 0.012
    x0 = 0.04
    for i, (title, val, sub, color) in enumerate(kpis):
        ax_c = fig.add_axes([x0 + i * (card_w + gap), 0.72, card_w, 0.12])
        ax_c.set_axis_off()
        ax_c.add_patch(
            patches.FancyBboxPatch(
                (0.02, 0.04), 0.96, 0.92,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#f8fafc", edgecolor=color, linewidth=1.6,
            )
        )
        ax_c.text(0.5, 0.76, title, fontsize=8.5, fontweight="bold", color="#334155", ha="center")
        ax_c.text(0.5, 0.44, val, fontsize=12.5, fontweight="bold", color=color, ha="center")
        ax_c.text(0.5, 0.16, sub, fontsize=7.5, color="#64748b", ha="center")

    # Workflow flowchart
    ax_wf = fig.add_axes([0.04, 0.50, 0.92, 0.19])
    ax_wf.set_axis_off()
    ax_wf.text(0.0, 0.92, "End-to-End 6-Step Extraction Workflow", fontsize=11.5, fontweight="bold", color="#0f172a")

    steps = [
        ("Step 1\nAlign & Binarise", "Pair by ID; verify\nCT grid (0 mismatch)\n& score containment", "#e0f2fe", "#0284c7"),
        ("Step 2\nClean ImageCAS", "2.0 mm distance gate,\nostium tip exclusion,\ncontrast-blob & islands", "#dcfce7", "#16a34a"),
        ("Step 3\nResidual Wall", "(Clean ∪ Lumen) − Lumen,\n26-conn to lumen,\nring check (12 sectors)", "#fef9c3", "#ca8a04"),
        ("Step 4\nValidation Gate", "Thickness, HU range,\nzero-thick, leakage,\nring completeness", "#fae8ff", "#9333ea"),
        ("Step 5\nPlaque Metrics", "Per-vessel & SCCT\nsegment PB, cross-\nsections & HU classes", "#ffe4e6", "#e11d48"),
        ("Step 6\nPilot -> Scale", "30-case pilot tuned,\nthen scaled across\nall 796 cases (22.8m)", "#f1f5f9", "#475569"),
    ]
    bw = 0.145
    bgap = 0.024
    for idx, (st_title, st_body, fc, ec) in enumerate(steps):
        bx = idx * (bw + bgap)
        ax_wf.add_patch(
            patches.FancyBboxPatch(
                (bx, 0.08), bw, 0.74,
                boxstyle="round,pad=0.015,rounding_size=0.05",
                facecolor=fc, edgecolor=ec, linewidth=1.4,
            )
        )
        ax_wf.text(bx + bw / 2, 0.67, st_title, fontsize=8.5, fontweight="bold", color="#0f172a", ha="center", va="center")
        ax_wf.text(bx + bw / 2, 0.29, st_body, fontsize=7.3, color="#334155", ha="center", va="center")
        if idx < len(steps) - 1:
            ax_wf.annotate(
                "", xy=(bx + bw + bgap - 0.003, 0.45), xytext=(bx + bw + 0.003, 0.45),
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.5),
            )

    # Detailed technical explanation boxes
    ax_txt = fig.add_axes([0.04, 0.045, 0.92, 0.43])
    ax_txt.set_axis_off()
    left_text = (
        "HOW THE EXTRACTION WORKS (CORE DESIGN)\n"
        "• Core Principle: ImageCAS gives the outer vessel boundary (lumen + wall) plus surrounding artifacts\n"
        "  (aorta, atrium, cardiac veins, sternum, islands), whereas ImageCAS-X gives a refined multi-class\n"
        "  lumen-only mask (SCCT segments 1–18). Subtracting ImageCAS-X from a cleaned ImageCAS outer\n"
        "  mask isolates the hollow donut-shaped vessel wall.\n"
        "• Step 1 (Alignment & Pairing): Matched 796 cases by ID (1.coronary.nii.gz <-> Img_001_Image.nii.gz\n"
        "  <-> Img_001_0000.nii.gz). Verified 0 grid mismatches across all 796 paired cases.\n"
        "• Step 2 (Non-Coronary Filtering): Cropped to foreground bbox (~10x speedup), computed 3D physical\n"
        "  Euclidean distance from lumen, and applied four sequential filters:\n"
        "   1) Distance Gate (<= 2.0 mm): drops sternum, distant non-coronary arteries, and distant aorta.\n"
        "   2) Ostium Wall-Unknown Zone: isolates missing partial ostia at proximal tips of pRCA (seg 1)\n"
        "      and LM (seg 5) within 1.5 mm so incomplete ostia do not trigger zero-thickness penalties.\n"
        "   3) Contrast-Blob Suppression: removes contiguous outer blobs (> 1.2 mm, >= 15 vox) at\n"
        "      contrast HU (>= max(220, 0.75 * lumen_med)) from atrium/veins, preserving calcifications.\n"
        "   4) Connectivity Filter: retains only regions 26-connected to the ImageCAS-X lumen."
    )
    right_text = (
        "RESIDUAL CLEANING, VALIDATION & PLAQUE METRICS\n"
        "• Step 3 (Thin-Wall-Safe Cleanup): Computed wall = (cleaned_outer) - lumen, masked out\n"
        "  ostium-unknown zones, dropped fragments < 12 voxels or disconnected from lumen, and\n"
        "  pruned isolated 1-voxel outer spurs (> 1.2 mm) without eroding 1–2 voxel donut rings.\n"
        "• Step 4 (Quantitative Validation Gate): Evaluated every case before trusting downstream\n"
        "  metrics. Gate thresholds: containment >= 0.70, wall_vox >= 1000, zero_thick <= 0.35,\n"
        "  P95 thickness <= 2.2 mm, leakage (>2.2 mm) <= 0.10, ring completeness >= 0.55, and\n"
        "  contrast-band HU <= 0.30. Perpendicular cross-sections along the 3D lumen skeleton\n"
        "  were sampled every 5 points and scored across 12 x 30-deg sectors for ring closure.\n"
        "• Step 5 (Plaque Burden & HU Subtyping): Computed volumetric and cross-sectional plaque\n"
        "  burden PB = Wall / (Wall + Lumen) globally, per-vessel (LM, LAD, LCx, RCA), and per\n"
        "  SCCT segment. Classified wall voxels by CT intensity: Low-Attenuation (< 30 HU),\n"
        "  Non-Calcified (30–130 HU), and Calcified (>= 130 HU).\n"
        "• Pilot-to-Scale Tuning (Step 6): 30-case pilot caught overly wide ostium masking; tightening\n"
        "  ostium_zone_radius to 1.5 mm at proximal tips raised LM ring completeness 0.557 -> 0.767."
    )
    ax_txt.set_xlim(0, 1)
    ax_txt.set_ylim(0, 1)
    ax_txt.text(0.0, 0.97, left_text, fontsize=7.6, va="top", color="#1e293b", linespacing=1.40)
    ax_txt.text(0.51, 0.97, right_text, fontsize=7.6, va="top", color="#1e293b", linespacing=1.40)
    ax_txt.plot([0.495, 0.495], [0.04, 0.98], color="#cbd5e1", lw=1.0)

    _add_footer(fig, 1, total_pages)
    pdf.savefig(fig)
    plt.close(fig)


def _page2_distributions(pdf: PdfPages, df: pd.DataFrame, total_pages: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.69, 8.27), dpi=150)
    fig.suptitle(
        "Step 1–4 Quantitative Validation Distributions Across Full Cohort (N = 796 Cases)",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    # 1. Containment score
    ax = axes[0, 0]
    ax.hist(df["containment_score"], bins=35, color="#2563eb", alpha=0.82, edgecolor="white")
    ax.axvline(0.70, color="#dc2626", ls="--", lw=1.5, label="Gate min (0.70)")
    ax.axvline(df["containment_score"].median(), color="#0f172a", ls="-", lw=1.5, label=f"Med ({df['containment_score'].median():.3f})")
    ax.set_title("Step 1: Lumen Containment in ImageCAS")
    ax.set_xlabel("Containment Score")
    ax.set_ylabel("Cases")
    ax.legend(fontsize=7.5)

    # 2. Thickness median & P95
    ax = axes[0, 1]
    ax.hist(df["thickness_median_mm"], bins=28, color="#0d9488", alpha=0.75, label=f"Median (med={df['thickness_median_mm'].median():.2f}mm)")
    ax.hist(df["thickness_p95_mm"], bins=28, color="#f59e0b", alpha=0.65, label=f"P95 (med={df['thickness_p95_mm'].median():.2f}mm)")
    ax.axvline(2.2, color="#dc2626", ls="--", lw=1.5, label="Leakage cap (2.2mm)")
    ax.set_title("Step 4: Radial Wall Thickness Distribution")
    ax.set_xlabel("Thickness (mm)")
    ax.set_ylabel("Cases")
    ax.legend(fontsize=7.5)

    # 3. Zero-thickness fraction
    ax = axes[0, 2]
    ax.hist(df["zero_thickness_fraction"], bins=35, color="#7c3aed", alpha=0.80, edgecolor="white")
    ax.axvline(0.35, color="#dc2626", ls="--", lw=1.5, label="Gate max (0.35)")
    ax.axvline(df["zero_thickness_fraction"].median(), color="#0f172a", ls="-", lw=1.5, label=f"Med ({df['zero_thickness_fraction'].median():.3f})")
    ax.set_title("Step 4: Zero-Thickness Fraction")
    ax.set_xlabel("Fraction of Lumen Surface Uncovered")
    ax.set_ylabel("Cases")
    ax.legend(fontsize=7.5)

    # 4. Wall HU median & contrast-band fraction
    ax = axes[1, 0]
    ax.scatter(df["wall_hu_median"], 100 * df["contrast_hu_fraction"], s=12, alpha=0.55, color="#e11d48")
    ax.axhline(30.0, color="#dc2626", ls="--", lw=1.3, label="Contrast blur gate (30%)")
    ax.axvline(df["wall_hu_median"].median(), color="#0f172a", ls=":", lw=1.3, label=f"Med HU ({df['wall_hu_median'].median():.0f})")
    ax.set_title("Step 4: Wall HU vs Contrast Blur %", fontsize=10.5)
    ax.set_xlabel("Wall Median CT Intensity (HU)")
    ax.set_ylabel("Contrast-Band Voxels (%)")
    ax.legend(fontsize=7.5)

    # 5. Ring completeness
    ax = axes[1, 1]
    ax.hist(df["ring_completeness_mean"], bins=35, color="#16a34a", alpha=0.82, edgecolor="white")
    ax.axvline(0.55, color="#dc2626", ls="--", lw=1.5, label="Gate min (0.55)")
    ax.axvline(df["ring_completeness_mean"].median(), color="#0f172a", ls="-", lw=1.5, label=f"Med ({df['ring_completeness_mean'].median():.3f})")
    ax.set_title("Step 3–4: Ring Completeness", fontsize=10.5)
    ax.set_xlabel("Mean 12-Sector Angular Coverage (0–1)")
    ax.set_ylabel("Cases")
    ax.legend(fontsize=7.5)

    # 6. Step 2 cleaning voxel counts (boxplot log scale)
    ax = axes[1, 2]
    data_clean = [
        np.maximum(1, df["removed_by_dist_vox"]),
        np.maximum(1, df["ostium_unknown_vox"]),
        np.maximum(1, df["removed_contrast_blob_vox"]),
        np.maximum(1, df["removed_islands_vox"]),
    ]
    ax.boxplot(data_clean, tick_labels=["Dist\nGate", "Ostium\nZone", "Contrast\nBlob", "Islands"], showfliers=False)
    ax.set_yscale("log")
    ax.set_title("Step 2: Voxels Excluded (Log Scale)", fontsize=10.5)
    ax.set_ylabel("Voxels Removed / Excluded")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.09, wspace=0.28, hspace=0.36)
    _add_footer(fig, 2, total_pages)
    pdf.savefig(fig)
    plt.close(fig)


def _page3_vessel_segment_results(
    pdf: PdfPages, df: pd.DataFrame, seg: pd.DataFrame, total_pages: int
) -> None:
    fig = plt.figure(figsize=(11.69, 8.27), dpi=150)
    fig.suptitle(
        "Step 5: Per-Vessel & Per-Segment Plaque Burden, Composition, and Quality Summary",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    pseg = seg[seg["validation_passed"]].copy()

    # Left: Per-vessel Plaque Burden & Ring Completeness
    ax1 = fig.add_axes([0.06, 0.56, 0.40, 0.32])
    vessels = ["LM", "LAD", "LCx", "RCA"]
    v_pb = [pseg[pseg["vessel"] == v]["volumetric_plaque_burden"].median() for v in vessels]
    v_cspb = [pseg[pseg["vessel"] == v]["cs_plaque_burden_mean"].median() for v in vessels]
    v_ring = [pseg[pseg["vessel"] == v]["ring_completeness_mean"].median() for v in vessels]
    x = np.arange(len(vessels))
    w = 0.26
    ax1.bar(x - w, v_pb, width=w, label="Volumetric PB", color="#2563eb")
    ax1.bar(x, v_cspb, width=w, label="Cross-Sec PB", color="#0ea5e9")
    ax1.bar(x + w, v_ring, width=w, label="Ring Completeness", color="#16a34a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vessels)
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Median Plaque Burden & Ring Completeness by Vessel")
    ax1.legend(fontsize=8)
    for i in range(len(vessels)):
        ax1.text(x[i] - w, v_pb[i] + 0.02, f"{v_pb[i]:.2f}", ha="center", fontsize=7)
        ax1.text(x[i], v_cspb[i] + 0.02, f"{v_cspb[i]:.2f}", ha="center", fontsize=7)
        ax1.text(x[i] + w, v_ring[i] + 0.02, f"{v_ring[i]:.2f}", ha="center", fontsize=7)

    # Right: HU Plaque Composition by Vessel (stacked bar)
    ax2 = fig.add_axes([0.55, 0.56, 0.41, 0.32])
    lap_s, ncp_s, calc_s = [], [], []
    for v in vessels:
        sub = pseg[pseg["vessel"] == v]
        tot = sub["lap_vol_mm3"] + sub["ncp_vol_mm3"] + sub["calc_vol_mm3"]
        valid = tot > 0
        lap_s.append(float(np.median((sub.loc[valid, "lap_vol_mm3"] / tot[valid]))))
        ncp_s.append(float(np.median((sub.loc[valid, "ncp_vol_mm3"] / tot[valid]))))
        calc_s.append(float(np.median((sub.loc[valid, "calc_vol_mm3"] / tot[valid]))))
    # Normalize stacks slightly for display clarity
    sums = np.array(lap_s) + np.array(ncp_s) + np.array(calc_s)
    lap_n = np.array(lap_s) / sums * 100
    ncp_n = np.array(ncp_s) / sums * 100
    calc_n = np.array(calc_s) / sums * 100
    ax2.bar(x, lap_n, width=0.5, label="Low-Attenuation (<30 HU)", color="#ef4444")
    ax2.bar(x, ncp_n, width=0.5, bottom=lap_n, label="Non-Calcified (30–130 HU)", color="#f59e0b")
    ax2.bar(x, calc_n, width=0.5, bottom=lap_n + ncp_n, label="Calcified (>=130 HU)", color="#38bdf8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(vessels)
    ax2.set_ylabel("Relative Composition (%)")
    ax2.set_title("Wall HU Subtype Composition by Vessel (Passed Cases)")
    ax2.legend(fontsize=7.5, loc="upper right")

    # Bottom: Per-segment table (SCCT segments present)
    ax_tbl = fig.add_axes([0.04, 0.05, 0.92, 0.45])
    ax_tbl.set_axis_off()
    ax_tbl.text(0.0, 0.96, "Per-Segment Quantitative Summary (SCCT Segments, Passed Cases N = 793)", fontsize=10.5, fontweight="bold", color="#0f172a")

    grp = (
        pseg.groupby(["segment_id", "segment_name", "vessel"])
        .agg(
            n=("case_id", "nunique"),
            wall_vol=("wall_vol_mm3", "median"),
            pb=("volumetric_plaque_burden", "median"),
            cs_pb=("cs_plaque_burden_mean", "median"),
            ring=("ring_completeness_mean", "median"),
            thick=("wall_thickness_median_mm", "median"),
            hu=("wall_hu_median", "median"),
            calc=("calc_vol_mm3", "median"),
        )
        .reset_index()
    )
    rows_txt = []
    for _, r in grp.iterrows():
        rows_txt.append([
            f"{int(r['segment_id'])}",
            r["segment_name"],
            r["vessel"],
            f"{int(r['n'])}",
            f"{r['wall_vol']:.1f}",
            f"{r['pb']:.3f}",
            f"{r['cs_pb']:.3f}",
            f"{r['ring']:.3f}",
            f"{r['thick']:.2f}",
            f"{r['hu']:.0f}",
            f"{r['calc']:.1f}",
        ])
    cols = ["Seg", "Name", "Vessel", "Cases", "Wall Vol\n(mm3)", "Vol PB", "CS PB", "Ring\nComp", "Thick\n(mm)", "Med HU", "Calc Vol\n(mm3)"]
    tbl = ax_tbl.table(
        cellText=rows_txt,
        colLabels=cols,
        loc="center",
        bbox=[0.0, 0.02, 1.0, 0.90],
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    for (r_i, c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r_i % 2 == 0:
            cell.set_facecolor("#f8fafc")
        cell.set_edgecolor("#cbd5e1")

    _add_footer(fig, 3, total_pages)
    pdf.savefig(fig)
    plt.close(fig)


def _page4_flags_limitations(pdf: PdfPages, df: pd.DataFrame, total_pages: int) -> None:
    fig = plt.figure(figsize=(11.69, 8.27), dpi=150)
    fig.suptitle(
        "Quality Flags, Flagged Cases, Limitations & 3D Slicer Usage Guide",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    # Top-left: Quality Flags table
    ax_f = fig.add_axes([0.04, 0.62, 0.45, 0.27])
    ax_f.set_axis_off()
    ax_f.text(0.0, 0.94, "Cohort Quality Flags (N = 796)", fontsize=10.5, fontweight="bold", color="#0f172a")
    flag_rows = []
    flag_defs = [
        ("flag_misalignment", "Containment < 0.70"),
        ("flag_ostium_excluded", "Partial ostium (1.5 mm)"),
        ("flag_zero_thickness", "Zero-thickness > 0.35"),
        ("flag_leakage_detected", "P95>2.2mm or >10%>2.2"),
        ("flag_contrast_blur", "Contrast HU > 30%"),
    ]
    for col, desc in flag_defs:
        cnt = int(df[col].sum())
        flag_rows.append([col, desc, f"{cnt}/{len(df)} ({100*cnt/len(df):.1f}%)"])
    t1 = ax_f.table(
        cellText=flag_rows,
        colLabels=["Quality Flag", "Criterion", "Triggered"],
        colWidths=[0.36, 0.36, 0.28],
        bbox=[0.0, 0.02, 1.0, 0.84],
        cellLoc="left",
    )
    t1.auto_set_font_size(False)
    t1.set_fontsize(7.3)
    for (r_i, _), cell in t1.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("#cbd5e1")

    # Top-right: 3 Failed cases table
    ax_fail = fig.add_axes([0.51, 0.62, 0.45, 0.27])
    ax_fail.set_axis_off()
    ax_fail.text(0.0, 0.94, "Flagged Validation Failures (3 / 796 = 0.4%)", fontsize=10.5, fontweight="bold", color="#b91c1c")
    failed = df[~df["validation_passed"]]
    f_rows = []
    for _, r in failed.iterrows():
        reason_str = str(r["failure_reasons"]).replace(";", "\n")
        f_rows.append([
            f"Img_{int(r['case_id']):03d}",
            f"{r['containment_score']:.3f}",
            f"{r['zero_thickness_fraction']:.3f}",
            f"{r['ring_completeness_mean']:.3f}",
            reason_str,
        ])
    t2 = ax_fail.table(
        cellText=f_rows,
        colLabels=["Case", "Contain", "ZeroThk", "Ring", "Failure Reason(s)"],
        colWidths=[0.15, 0.14, 0.14, 0.13, 0.44],
        bbox=[0.0, 0.22, 1.0, 0.64],
        cellLoc="center",
    )
    t2.auto_set_font_size(False)
    t2.set_fontsize(7.3)
    for (r_i, _), cell in t2.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#7f1d1d")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#fef2f2")
        cell.set_edgecolor("#fca5a5")
    ax_fail.text(
        0.0,
        0.15,
        "Note: All 3 failures are caused by partial ImageCAS branch coverage relative to\n"
        "ImageCAS-X (~27–33% of lumen outside ImageCAS), not leakage or misalignment.",
        fontsize=7.8,
        color="#334155",
        va="top",
    )

    # Bottom text: Resolution limits, Interpretation, Deliverables & 3D Slicer guide
    ax_b = fig.add_axes([0.04, 0.055, 0.92, 0.53])
    ax_b.set_axis_off()
    lim_txt = (
        "KEY LIMITATIONS & SCIENTIFIC INTERPRETATION\n"
        "1. Sub-Millimetre Resolution Ceiling: Typical CCTA voxel spacing is ~0.35 x 0.35 x 0.50 mm. A physiological\n"
        "   coronary wall (1–2 mm) spans only 1–3 voxels. Thus extracted thickness (median 0.64 mm, P95 1.38 mm)\n"
        "   and plaque burden should be treated as relative anatomical indicators, not absolute histology.\n"
        "2. Approximate Wall Annotation: The residual wall mask represents the outer tissue envelope around the\n"
        "   ImageCAS-X lumen (incorporating plaque + media/adventitia + any perivascular boundary partial volume).\n"
        "   Separating calcified vs. non-calcified vs. low-attenuation components relies on the CT HU step.\n"
        "3. Ostium & Missing-Branch Handling: Proximal ostia (pRCA/LM) lacking ImageCAS coverage are masked as\n"
        "   ostium-unknown (1.5 mm zone) so they do not bias zero-thickness metrics. Where ImageCAS omitted distal\n"
        "   branches present in ImageCAS-X (~8% median zero-thickness), fallbacks (radius-grown synthetic wall,\n"
        "   CT-guided outer boundary refinement, or weak-prior ML wall model) can be applied if full coverage is needed.\n"
        "4. Partial-Volume Blur: Near high-contrast lumens (400–600 HU), 1-voxel boundary blur can raise HU;\n"
        "   across all 796 cases, contrast-band HU fraction stayed low (median 2.8%, max 8.6% — 0 cases > 30%)."
    )
    deliv_txt = (
        "DELIVERABLES & 3D SLICER VISUALIZATION\n"
        "• Wall Masks (796 NIfTI files):  D:\\AICOE- Ishan\\Codes\\wall_extraction\\wall_masks\\Img_<ID>_wall.nii.gz\n"
        "  (Exact CT grid match: size, spacing, origin, direction; uint8 binary label [0, 1])\n"
        "• Case & Segment Reports:        D:\\AICOE- Ishan\\Codes\\wall_extraction\\reports\\{case_summary_full,segment_plaque_metrics_full}.csv\n"
        "• Manifest & QA Plots (30 PNGs): D:\\AICOE- Ishan\\Codes\\wall_extraction\\{reports\\paired_cases_manifest.csv, pilot_qa_plots\\}\n"
        "• Pipeline Source Code:          D:\\AICOE- Ishan\\Codes\\wall_extraction\\{config,pipeline_core,qa_plots,run_pipeline}.py\n"
        "HOW TO INSPECT IN 3D SLICER: (1) Load CT volume (Img_XXX_0000.nii.gz) as Volume; (2) Load wall mask\n"
        "(Img_XXX_wall.nii.gz) with Description = Segmentation -> Show 3D; (3) Load ImageCAS-X (X.coronary.nii.gz) to overlay lumen."
    )
    ax_b.text(0.0, 0.98, lim_txt, fontsize=7.9, va="top", color="#1e293b", linespacing=1.38)
    ax_b.text(0.0, 0.36, deliv_txt, fontsize=7.7, va="top", color="#0f172a", linespacing=1.40,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8"))

    _add_footer(fig, 4, total_pages)
    pdf.savefig(fig)
    plt.close(fig)


def _embed_qa_page(
    pdf: PdfPages,
    title: str,
    case_ids: List[int],
    captions: List[str],
    page_num: int,
    total_pages: int,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait fits stacked 3:2 QA panels cleanly
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    n = len(case_ids)
    top_y = 0.94
    slot_h = 0.295
    gap = 0.015
    for i, (cid, cap) in enumerate(zip(case_ids, captions)):
        img_path = os.path.join(PILOT_QA_DIR, f"qa_case_{cid:03d}.png")
        y_bot = top_y - (i + 1) * slot_h - i * gap
        ax = fig.add_axes([0.04, y_bot + 0.02, 0.92, slot_h - 0.035])
        ax.set_axis_off()
        if os.path.exists(img_path):
            im = Image.open(img_path)
            ax.imshow(im)
        else:
            ax.text(0.5, 0.5, f"Missing QA plot: {img_path}", ha="center", va="center")
        fig.text(0.5, y_bot + 0.004, cap, ha="center", fontsize=8.5, fontweight="bold", color="#334155")

    _add_footer(fig, page_num, total_pages)
    pdf.savefig(fig)
    plt.close(fig)


def build_pdf() -> None:
    df = pd.read_csv(os.path.join(REPORTS_DIR, "case_summary_full.csv"))
    seg = pd.read_csv(os.path.join(REPORTS_DIR, "segment_plaque_metrics_full.csv"))
    total_pages = 6

    with PdfPages(OUT_PDF) as pdf:
        _page1_executive_summary(pdf, df, total_pages)
        _page2_distributions(pdf, df, total_pages)
        _page3_vessel_segment_results(pdf, df, seg, total_pages)
        _page4_flags_limitations(pdf, df, total_pages)
        _embed_qa_page(
            pdf,
            "Visual QA Showcase — Representative Passing Cases",
            [1, 2, 517],
            [
                "Case 001: Containment 0.941 | Thick Med 0.63 mm | Ring 0.89 | Wall Med 50 HU",
                "Case 002: Containment 0.962 | Thick Med 0.72 mm | Ring 0.91 | Wall Med 22 HU",
                "Case 517: Containment 0.964 | Thick Med 0.79 mm | Ring 0.91 | Wall Med 40 HU",
            ],
            5,
            total_pages,
        )
        _embed_qa_page(
            pdf,
            "Visual QA Showcase — Heavy Artifact Exclusion & Borderline Cases",
            [8, 173, 307],
            [
                "Case 008: Heavy non-coronary exclusion (yellow, 58.5k dist-gated vox) | Ring 0.82 | Wall Med 77 HU",
                "Case 173: Borderline containment (0.714) — ImageCAS missed 2 side branches (cyan) | Ring 0.72",
                "Case 307: High-burden / calcified wall (120k wall vox, P95 1.76 mm, Med 94 HU) | Ring 0.84",
            ],
            6,
            total_pages,
        )

    print(f"Saved PDF report: {OUT_PDF} ({os.path.getsize(OUT_PDF) / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
