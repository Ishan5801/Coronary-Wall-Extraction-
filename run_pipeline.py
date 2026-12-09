"""CLI runner for Step 6 (Pilot & Full Dataset Execution) of Coronary Wall Extraction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config import (
    CasePaths,
    EXCLUDED_MASK_DIR,
    OUTPUT_ROOT,
    PILOT_QA_DIR,
    PipelineConfig,
    REPORTS_DIR,
    WALL_MASK_DIR,
    discover_paired_cases,
)
from pipeline_core import process_single_case
from qa_plots import save_case_qa_plot


def _worker_task(
    args: Tuple[CasePaths, PipelineConfig, str, str, bool, str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    paths, cfg, wall_dir, excl_dir, make_qa, qa_dir = args
    case_summary, seg_rows, cs_rows = process_single_case(
        paths,
        cfg,
        wall_out_dir=wall_dir,
        excluded_out_dir=excl_dir if cfg.save_excluded_masks else None,
    )
    if make_qa:
        png_path = os.path.join(qa_dir, f"qa_case_{paths.case_id:03d}.png")
        save_case_qa_plot(paths, case_summary["wall_mask_path"], case_summary, cs_rows, png_path)
        case_summary["qa_plot_path"] = png_path
    return case_summary, seg_rows


def _select_pilot_cases(paired: List[CasePaths], n_pilot: int) -> List[CasePaths]:
    """Select n_pilot cases evenly across the dataset, always including anchor cases 1,2,8,11,13."""
    if n_pilot >= len(paired):
        return paired
    by_id = {c.case_id: c for c in paired}
    anchors = [by_id[cid] for cid in [1, 2, 8, 11, 13] if cid in by_id]
    anchor_ids = {c.case_id for c in anchors}
    remaining = [c for c in paired if c.case_id not in anchor_ids]
    need = max(0, n_pilot - len(anchors))
    if need > 0:
        idx = np.linspace(0, len(remaining) - 1, need, dtype=int)
        sampled = [remaining[i] for i in idx]
    else:
        sampled = []
    return sorted(anchors + sampled, key=lambda c: c.case_id)


def _write_summary_markdown(
    df_cases: pd.DataFrame,
    df_segs: pd.DataFrame,
    unmatched: Dict[str, List[int]],
    mode: str,
    elapsed_s: float,
    out_path: str,
) -> None:
    n_total = len(df_cases)
    n_pass = int(df_cases["validation_passed"].sum()) if n_total else 0
    pass_rate = 100.0 * n_pass / max(1, n_total)

    lines = [
        f"# Coronary Wall Extraction Validation Report ({mode})",
        "",
        f"- **Cases processed**: {n_total}",
        f"- **Elapsed time**: {elapsed_s:.1f} s",
        f"- **Validation pass rate**: {n_pass} / {n_total} ({pass_rate:.1f}%)",
        f"- **Unmatched ImageCAS-X IDs (no ImageCAS/CT)**: {unmatched['icasx_missing_in_icas']}",
        f"- **ImageCAS cases without ImageCAS-X**: {len(unmatched['icas_missing_in_icasx'])}",
        "",
        "## Cohort Summary Metrics (Median [IQR])",
        "",
        "| Metric | Median | P25 | P75 |",
        "| --- | ---: | ---: | ---: |",
    ]
    metric_cols = [
        ("containment_score", "Containment score"),
        ("thickness_median_mm", "Wall thickness median (mm)"),
        ("thickness_p95_mm", "Wall thickness P95 (mm)"),
        ("zero_thickness_fraction", "Zero-thickness fraction"),
        ("leakage_fraction", "Leakage fraction (>2.2mm)"),
        ("wall_hu_median", "Wall median HU"),
        ("contrast_hu_fraction", "Contrast-band HU fraction"),
        ("ring_completeness_mean", "Ring completeness (0-1)"),
        ("volumetric_plaque_burden", "Volumetric plaque burden"),
        ("cs_plaque_burden_mean", "Cross-sectional plaque burden"),
    ]
    for col, label in metric_cols:
        if col in df_cases.columns:
            p25, p50, p75 = np.percentile(df_cases[col].dropna(), [25, 50, 75])
            lines.append(f"| {label} | {p50:.3f} | {p25:.3f} | {p75:.3f} |")

    lines.extend(["", "## Quality Flags Breakdown", ""])
    for flag in [
        "flag_misalignment",
        "flag_ostium_excluded",
        "flag_zero_thickness",
        "flag_leakage_detected",
        "flag_contrast_blur",
    ]:
        if flag in df_cases.columns:
            cnt = int(df_cases[flag].sum())
            lines.append(f"- `{flag}`: {cnt} / {n_total} ({100.0 * cnt / max(1, n_total):.1f}%)")

    if not df_cases[~df_cases["validation_passed"]].empty:
        lines.extend(["", "## Failure Reasons Counts", ""])
        vc = df_cases.loc[~df_cases["validation_passed"], "failure_reasons"].value_counts()
        for reason, cnt in vc.items():
            lines.append(f"- `{reason}`: {cnt}")

    if not df_segs.empty:
        lines.extend(["", "## Per-Vessel Plaque Summary (Passed Cases Only)", ""])
        passed_segs = df_segs[df_segs["validation_passed"]]
        if not passed_segs.empty:
            grp = passed_segs.groupby("vessel").agg(
                cases=("case_id", "nunique"),
                wall_vol_med=("wall_vol_mm3", "median"),
                pb_med=("volumetric_plaque_burden", "median"),
                cs_pb_med=("cs_plaque_burden_mean", "median"),
                ring_med=("ring_completeness_mean", "median"),
                calc_vol_med=("calc_vol_mm3", "median"),
            )
            lines.append("| Vessel | Cases | Wall Vol Med (mm3) | Vol PB Med | CS PB Med | Ring Comp Med | Calc Vol Med (mm3) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for vessel, r in grp.iterrows():
                lines.append(
                    f"| {vessel} | {int(r['cases'])} | {r['wall_vol_med']:.1f} | "
                    f"{r['pb_med']:.3f} | {r['cs_pb_med']:.3f} | {r['ring_med']:.3f} | {r['calc_vol_med']:.1f} |"
                )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Coronary Wall Mask Extraction Pipeline")
    parser.add_argument("--mode", choices=["pilot", "all"], default="pilot")
    parser.add_argument("--n-pilot", type=int, default=30)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-wall-dist-mm", type=float, default=2.0)
    parser.add_argument("--save-excluded", action="store_true")
    parser.add_argument("--qa-count", type=int, default=30)
    args = parser.parse_args()

    cfg = PipelineConfig(
        max_wall_dist_mm=args.max_wall_dist_mm,
        save_excluded_masks=args.save_excluded,
        workers=args.workers,
    )

    paired, unmatched = discover_paired_cases()
    print(f"Paired cases found: {len(paired)}")
    print(f"Unmatched ICASX (missing ICAS/CT): {unmatched['icasx_missing_in_icas']}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(WALL_MASK_DIR, exist_ok=True)

    # Save pairing manifest
    manifest_df = pd.DataFrame(
        [
            {
                "case_id": c.case_id,
                "icas_mask": c.icas_mask,
                "icasx_mask": c.icasx_mask,
                "ct_volume": c.ct_volume,
            }
            for c in paired
        ]
    )
    manifest_df.to_csv(os.path.join(REPORTS_DIR, "paired_cases_manifest.csv"), index=False)

    if args.mode == "pilot":
        selected = _select_pilot_cases(paired, args.n_pilot)
        qa_ids = {c.case_id for c in selected[: args.qa_count]}
        suffix = "pilot"
    else:
        selected = paired
        pilot_subset = _select_pilot_cases(paired, args.qa_count)
        qa_ids = {c.case_id for c in pilot_subset}
        suffix = "full"

    print(f"Running mode={args.mode} on {len(selected)} cases with {args.workers} workers...")
    t0 = time.time()

    tasks = [
        (c, cfg, WALL_MASK_DIR, EXCLUDED_MASK_DIR, c.case_id in qa_ids, PILOT_QA_DIR)
        for c in selected
    ]

    case_rows: List[Dict[str, Any]] = []
    seg_rows_all: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_worker_task, t): t[0].case_id for t in tasks}
        done = 0
        for fut in as_completed(futures):
            cid = futures[fut]
            done += 1
            try:
                csum, srows = fut.result()
                case_rows.append(csum)
                seg_rows_all.extend(srows)
            except Exception as exc:
                errors.append({"case_id": cid, "error": repr(exc)})
                print(f"[ERROR] Case {cid}: {exc}")
            if done % 10 == 0 or done == len(selected):
                print(f"  Progress: {done}/{len(selected)} ({time.time() - t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    df_cases = pd.DataFrame(case_rows).sort_values("case_id").reset_index(drop=True)
    df_segs = pd.DataFrame(seg_rows_all).sort_values(["case_id", "segment_id"]).reset_index(drop=True)

    df_cases.to_csv(os.path.join(REPORTS_DIR, f"case_summary_{suffix}.csv"), index=False)
    df_segs.to_csv(os.path.join(REPORTS_DIR, f"segment_plaque_metrics_{suffix}.csv"), index=False)
    if errors:
        pd.DataFrame(errors).to_csv(os.path.join(REPORTS_DIR, f"errors_{suffix}.csv"), index=False)

    md_path = os.path.join(REPORTS_DIR, f"validation_summary_{suffix}.md")
    _write_summary_markdown(df_cases, df_segs, unmatched, suffix, elapsed, md_path)

    n_pass = int(df_cases["validation_passed"].sum()) if not df_cases.empty else 0
    print(f"\nDone in {elapsed:.1f}s! Passed: {n_pass}/{len(df_cases)}. Summary: {md_path}")


if __name__ == "__main__":
    main()
