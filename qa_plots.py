"""Visual QA plot generator for Step 4 validation of extracted coronary wall masks."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates

from config import CasePaths, SEGMENT_NAMES
from pipeline_core import _orthonormal_basis


def save_case_qa_plot(
    paths: CasePaths,
    wall_mask_path: str,
    case_summary: Dict[str, Any],
    cs_rows: List[Dict[str, Any]],
    out_png_path: str,
) -> None:
    """Render axial/coronal overview MIP + 4 perpendicular cross-sectional ring views."""
    ct_img = sitk.ReadImage(paths.ct_volume)
    ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    spacing_zyx = tuple(float(s) for s in ct_img.GetSpacing()[::-1])
    icas = sitk.GetArrayFromImage(sitk.ReadImage(paths.icas_mask)) > 0
    lumen = sitk.GetArrayFromImage(sitk.ReadImage(paths.icasx_mask)) > 0
    wall = sitk.GetArrayFromImage(sitk.ReadImage(wall_mask_path)) > 0

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=130)
    status = "PASS" if case_summary["validation_passed"] else f"FAIL ({case_summary['failure_reasons']})"
    fig.suptitle(
        f"Case {paths.case_id:03d} | {status} | "
        f"Thick p50={case_summary['thickness_median_mm']:.2f}mm p95={case_summary['thickness_p95_mm']:.2f}mm | "
        f"ZeroThick={case_summary['zero_thickness_fraction']:.2f} | Ring={case_summary['ring_completeness_mean']:.2f} | "
        f"WallHU p50={case_summary['wall_hu_median']:.0f}",
        fontsize=11,
        fontweight="bold",
    )

    # Panel 1: Axial slice with highest lumen area
    z_idx = int(np.argmax(np.sum(lumen, axis=(1, 2))))
    ax = axes[0, 0]
    ax.imshow(np.clip(ct[z_idx], -200, 600), cmap="gray")
    overlay = np.zeros((*ct[z_idx].shape, 4), dtype=np.float32)
    overlay[icas[z_idx] & (~lumen[z_idx]) & (~wall[z_idx])] = [1.0, 1.0, 0.0, 0.35]  # Excluded ICAS
    overlay[lumen[z_idx]] = [0.0, 0.7, 1.0, 0.65]  # Lumen cyan
    overlay[wall[z_idx]] = [1.0, 0.2, 0.2, 0.80]  # Wall red
    ax.imshow(overlay)
    ax.set_title(f"Axial z={z_idx} (Cyan=Lumen, Red=Wall, Yellow=Excluded ICAS)")
    ax.axis("off")

    # Panel 2: Coronal MIP-like projection of masks
    ax = axes[0, 1]
    bg_mip = np.max(np.clip(ct, -200, 600), axis=1)
    ax.imshow(bg_mip, cmap="gray", origin="lower", aspect=spacing_zyx[0] / spacing_zyx[2])
    ov_cor = np.zeros((*bg_mip.shape, 4), dtype=np.float32)
    ov_cor[np.any(icas & (~lumen) & (~wall), axis=1)] = [1.0, 1.0, 0.0, 0.35]
    ov_cor[np.any(lumen, axis=1)] = [0.0, 0.7, 1.0, 0.65]
    ov_cor[np.any(wall, axis=1)] = [1.0, 0.2, 0.2, 0.75]
    ax.imshow(ov_cor, origin="lower", aspect=spacing_zyx[0] / spacing_zyx[2])
    ax.set_title("Coronal Projection (Cyan=Lumen, Red=Wall, Yellow=Excluded)")
    ax.axis("off")

    # Panels 3..6: 4 representative perpendicular cross-sections (prefer proximal/mid LAD, RCA, LCx)
    chosen: List[Dict[str, Any]] = []
    if cs_rows:
        preferred_segs = [6, 1, 11, 7, 2, 5, 13]
        for s in preferred_segs:
            cand = [r for r in cs_rows if r["segment_id"] == s and r["lumen_area_mm2"] > 1.0]
            if cand:
                chosen.append(cand[len(cand) // 2])
            if len(chosen) >= 4:
                break
        if len(chosen) < 4:
            step = max(1, len(cs_rows) // 4)
            for r in cs_rows[::step]:
                if r not in chosen:
                    chosen.append(r)
                if len(chosen) >= 4:
                    break

    cs_axes = [axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    sp = np.array(spacing_zyx, dtype=np.float64)
    grid_step = float(min(spacing_zyx))
    coords_1d = np.arange(-4.5, 4.5 + 1e-6, grid_step)
    gu, gv = np.meshgrid(coords_1d, coords_1d, indexing="ij")

    for ax_cs, row in zip(cs_axes, chosen):
        p_vox = np.array([row["z"], row["y"], row["x"]], dtype=np.float64)
        p_mm = p_vox * sp
        # Approximate tangent from nearby cs_rows in same segment or z-axis fallback
        same_seg = [
            np.array([r["z"], r["y"], r["x"]]) * sp
            for r in cs_rows
            if r["segment_id"] == row["segment_id"]
        ]
        if len(same_seg) >= 3:
            pts_arr = np.array(same_seg)
            d2 = np.sum((pts_arr - p_mm) ** 2, axis=1)
            loc = pts_arr[d2 <= 6.0 ** 2]
            if len(loc) >= 2:
                _, _, vh = np.linalg.svd(loc - loc.mean(axis=0), full_matrices=False)
                tangent = vh[0]
            else:
                tangent = np.array([1.0, 0.0, 0.0])
        else:
            tangent = np.array([1.0, 0.0, 0.0])

        u_mm, v_mm = _orthonormal_basis(tangent)
        phys_offsets = gu[..., None] * u_mm + gv[..., None] * v_mm
        sample_vox = (p_mm[None, None, :] + phys_offsets) / sp[None, None, :]
        coords_3d = np.moveaxis(sample_vox, -1, 0)

        ct_sl = map_coordinates(ct, coords_3d, order=1, mode="constant", cval=-1000)
        lum_sl = map_coordinates(lumen.astype(np.uint8), coords_3d, order=0, mode="constant", cval=0) > 0
        wal_sl = map_coordinates(wall.astype(np.uint8), coords_3d, order=0, mode="constant", cval=0) > 0

        ax_cs.imshow(np.clip(ct_sl, -150, 550), cmap="gray")
        ov = np.zeros((*ct_sl.shape, 4), dtype=np.float32)
        ov[lum_sl] = [0.0, 0.7, 1.0, 0.55]
        ov[wal_sl] = [1.0, 0.2, 0.2, 0.75]
        ax_cs.imshow(ov)
        seg_name = SEGMENT_NAMES.get(row["segment_id"], str(row["segment_id"]))
        ax_cs.set_title(
            f"{seg_name} | PB={row['plaque_burden']:.2f} | Ring={row['ring_completeness']:.2f}\n"
            f"L={row['lumen_area_mm2']:.1f}mm2 W={row['wall_area_mm2']:.1f}mm2"
        )
        ax_cs.axis("off")

    for k in range(len(chosen), 4):
        cs_axes[k].axis("off")
        cs_axes[k].set_title("No cross-section")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    plt.savefig(out_png_path)
    plt.close(fig)
