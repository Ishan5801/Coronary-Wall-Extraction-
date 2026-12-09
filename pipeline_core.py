"""Core processing functions for Steps 1-5 of Coronary Wall Mask Extraction."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    label as cc_label,
)
from skimage.morphology import skeletonize

from config import CasePaths, PipelineConfig, SEGMENT_NAMES, SEGMENT_TO_VESSEL


_STRUCT_26 = np.ones((3, 3, 3), dtype=bool)
_STRUCT_6 = np.zeros((3, 3, 3), dtype=bool)
_STRUCT_6[1, 1, :] = True
_STRUCT_6[1, :, 1] = True
_STRUCT_6[:, 1, 1] = True


def _grids_match(a: sitk.Image, b: sitk.Image, tol: float = 1e-3) -> bool:
    if a.GetSize() != b.GetSize():
        return False
    if np.max(np.abs(np.array(a.GetSpacing()) - np.array(b.GetSpacing()))) > tol:
        return False
    if np.max(np.abs(np.array(a.GetOrigin()) - np.array(b.GetOrigin()))) > tol:
        return False
    if np.max(np.abs(np.array(a.GetDirection()) - np.array(b.GetDirection()))) > tol:
        return False
    return True


def _resample_to_reference(img: sitk.Image, ref: sitk.Image) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(img)


def step1_align_and_binarise(
    paths: CasePaths,
) -> Tuple[sitk.Image, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Step 1: Load CT & masks, verify/resample to CT grid, binarise, score containment."""
    ct_img = sitk.ReadImage(paths.ct_volume)
    icas_img = sitk.ReadImage(paths.icas_mask)
    icasx_img = sitk.ReadImage(paths.icasx_mask)

    icas_resampled = False
    icasx_resampled = False
    if not _grids_match(icas_img, ct_img):
        icas_img = _resample_to_reference(icas_img, ct_img)
        icas_resampled = True
    if not _grids_match(icasx_img, ct_img):
        icasx_img = _resample_to_reference(icasx_img, ct_img)
        icasx_resampled = True

    ct_arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    icas_bin = sitk.GetArrayFromImage(icas_img) > 0
    icasx_labels = sitk.GetArrayFromImage(icasx_img).astype(np.int16)
    lumen_bin = icasx_labels > 0

    lumen_vox = int(np.sum(lumen_bin))
    icas_vox = int(np.sum(icas_bin))
    inter_vox = int(np.sum(icas_bin & lumen_bin))
    outside_vox = int(np.sum(lumen_bin & (~icas_bin)))
    containment = float(inter_vox / max(1, lumen_vox))
    outside_frac = float(outside_vox / max(1, lumen_vox))

    meta = {
        "icas_resampled": icas_resampled,
        "icasx_resampled": icasx_resampled,
        "icas_raw_vox": icas_vox,
        "lumen_vox": lumen_vox,
        "containment_score": containment,
        "lumen_outside_icas_vox": outside_vox,
        "lumen_outside_icas_frac": outside_frac,
    }
    return ct_img, ct_arr, icas_bin, icasx_labels, meta


def _find_ostium_unknown_zone(
    icas_bin: np.ndarray,
    icasx_labels: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, bool]:
    """Identify proximal ostium tip regions where ImageCAS-X is outside ImageCAS."""
    ostium_unknown = np.zeros_like(icas_bin, dtype=bool)
    pad = int(np.ceil(cfg.ostium_zone_radius_mm / min(spacing_zyx))) + 4
    for seg_id in cfg.ostium_segments:
        seg_mask = icasx_labels == seg_id
        if not np.any(seg_mask):
            continue
        partial_ostium = seg_mask & (~icas_bin)
        if not np.any(partial_ostium):
            continue

        # Operate on tight local bbox of seg_mask + pad for speed
        coords = np.argwhere(seg_mask)
        mins = np.maximum(0, coords.min(axis=0) - pad)
        maxs = np.minimum(icas_bin.shape, coords.max(axis=0) + pad + 1)
        sl = (slice(int(mins[0]), int(maxs[0])), slice(int(mins[1]), int(maxs[1])), slice(int(mins[2]), int(maxs[2])))

        seg_sub = seg_mask[sl]
        part_sub = partial_ostium[sl]
        other_sub = (icasx_labels[sl] > 0) & (icasx_labels[sl] != seg_id)

        if np.any(other_sub):
            d_to_distal = distance_transform_edt(~other_sub, sampling=spacing_zyx)
            max_d = float(np.max(d_to_distal[seg_sub]))
            # Restrict strictly to the proximal ostial tip (within 3.0 mm of farthest proximal point)
            prox_partial = part_sub & (d_to_distal >= max(0.0, max_d - 3.0))
        else:
            prox_partial = part_sub

        if np.any(prox_partial):
            d_zone = distance_transform_edt(~prox_partial, sampling=spacing_zyx)
            ostium_unknown[sl] |= d_zone <= cfg.ostium_zone_radius_mm

    return ostium_unknown, bool(np.any(ostium_unknown))


def step2_clean_imagecas(
    ct_arr: np.ndarray,
    icas_bin: np.ndarray,
    icasx_labels: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Step 2: Distance gate, ostium/aorta exclusion, contrast-leakage & island removal."""
    lumen_bin = icasx_labels > 0
    dist_from_lumen, nearest_idx = distance_transform_edt(
        ~lumen_bin, sampling=spacing_zyx, return_indices=True
    )
    nearest_seg = icasx_labels[tuple(nearest_idx)]

    # 1. Distance gate removes sternum, distant islands, non-coronary arteries, distant aorta
    icas_dist_gated = icas_bin & (dist_from_lumen <= cfg.max_wall_dist_mm)
    removed_by_dist = int(np.sum(icas_bin & (~icas_dist_gated)))

    # 2. Ostium wall-unknown zone (partial ostium present only in ImageCAS-X)
    ostium_unknown, ostium_excluded = _find_ostium_unknown_zone(
        icas_bin, icasx_labels, spacing_zyx, cfg
    )

    # 3. Contrast-filled adjacent structure suppression (atrium / cardiac veins / aortic root)
    # Remove outer regions (> contrast_blob_dist_mm) with lumen-like contrast HU forming contiguous patches
    lumen_hu_med = float(np.median(ct_arr[lumen_bin])) if np.any(lumen_bin) else 300.0
    contrast_low = max(cfg.contrast_min_hu, cfg.contrast_ratio_thresh * lumen_hu_med)
    contrast_high = max(contrast_low + 150.0, 1.35 * lumen_hu_med)

    cand_wall = icas_dist_gated & (~lumen_bin)
    outer_contrast = (
        cand_wall
        & (dist_from_lumen > cfg.contrast_blob_dist_mm)
        & (ct_arr >= contrast_low)
        & (ct_arr <= contrast_high)
    )
    # Keep only contiguous contrast blobs >= 15 voxels so isolated calcified specks are untouched
    oc_lbl, oc_n = cc_label(outer_contrast, structure=_STRUCT_26)
    removed_contrast_mask = np.zeros_like(icas_bin, dtype=bool)
    if oc_n > 0:
        counts = np.bincount(oc_lbl.ravel())
        big_ids = np.where(counts >= 15)[0]
        big_ids = big_ids[big_ids > 0]
        if len(big_ids) > 0:
            removed_contrast_mask = np.isin(oc_lbl, big_ids)

    icas_after_contrast = icas_dist_gated & (~removed_contrast_mask)

    # 4. Connectivity to lumen: drop isolated islands not connected to lumen
    outer_union = icas_after_contrast | lumen_bin
    cc_lbl, cc_n = cc_label(outer_union, structure=_STRUCT_26)
    if cc_n > 0:
        touch_ids = np.unique(cc_lbl[lumen_bin])
        touch_ids = touch_ids[touch_ids > 0]
        cleaned_outer = np.isin(cc_lbl, touch_ids)
    else:
        cleaned_outer = lumen_bin.copy()

    removed_islands = int(np.sum(outer_union & (~cleaned_outer)))
    excluded_zones = np.zeros(icas_bin.shape, dtype=np.uint8)
    excluded_zones[removed_contrast_mask] = 2
    excluded_zones[ostium_unknown] = 1

    meta = {
        "lumen_hu_median": lumen_hu_med,
        "removed_by_dist_vox": removed_by_dist,
        "removed_contrast_blob_vox": int(np.sum(removed_contrast_mask)),
        "removed_islands_vox": removed_islands,
        "ostium_excluded": ostium_excluded,
        "ostium_unknown_vox": int(np.sum(ostium_unknown)),
    }
    return (
        cleaned_outer,
        ostium_unknown,
        excluded_zones,
        dist_from_lumen,
        nearest_seg,
        meta,
    )


def step3_compute_and_clean_residual(
    cleaned_outer: np.ndarray,
    lumen_bin: np.ndarray,
    ostium_unknown: np.ndarray,
    dist_from_lumen: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Step 3: Subtract lumen, exclude ostium-unknown, remove tiny fragments/spurs."""
    wall = cleaned_outer & (~lumen_bin)
    if np.any(ostium_unknown):
        wall &= ~ostium_unknown

    raw_wall_vox = int(np.sum(wall))

    # Keep only wall components 26-connected to the lumen and >= min_wall_component_voxels
    lumen_dil = binary_dilation(lumen_bin, structure=_STRUCT_26)
    w_lbl, w_n = cc_label(wall, structure=_STRUCT_26)
    if w_n > 0:
        counts = np.bincount(w_lbl.ravel())
        touch_ids = np.unique(w_lbl[lumen_dil & wall])
        valid_ids = [int(i) for i in touch_ids if i > 0 and counts[i] >= cfg.min_wall_component_voxels]
        wall_clean = np.isin(w_lbl, valid_ids)
    else:
        wall_clean = np.zeros_like(wall, dtype=bool)

    # Safe spur pruning: remove 1-voxel outer tips (<=1 neighbor in wall) that sit > 1.2 mm away
    if cfg.apply_thin_spur_pruning and np.any(wall_clean):
        from scipy.ndimage import convolve
        kernel = np.ones((3, 3, 3), dtype=np.uint8)
        kernel[1, 1, 1] = 0
        nbr_count = convolve(wall_clean.astype(np.uint8), kernel, mode="constant", cval=0)
        spurs = wall_clean & (nbr_count <= 1) & (dist_from_lumen > 1.2)
        wall_clean = wall_clean & (~spurs)

    meta = {
        "wall_raw_vox": raw_wall_vox,
        "wall_clean_vox": int(np.sum(wall_clean)),
        "wall_fragments_removed_vox": raw_wall_vox - int(np.sum(wall_clean)),
    }
    return wall_clean, meta


def _orthonormal_basis(tangent: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t = tangent / (np.linalg.norm(tangent) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(t, ref)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(t, u)
    v /= np.linalg.norm(v) + 1e-12
    return u, v


def _sample_cross_sections(
    lumen_bin: np.ndarray,
    wall_bin: np.ndarray,
    icasx_labels: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    cfg: PipelineConfig,
) -> List[Dict[str, Any]]:
    """Sample perpendicular cross-sections along the lumen skeleton for ring & plaque burden metrics."""
    # Skeletonize on tight lumen bbox for speed
    l_coords = np.argwhere(lumen_bin)
    if len(l_coords) == 0:
        return []
    l_min = np.maximum(0, l_coords.min(axis=0) - 2)
    l_max = np.minimum(lumen_bin.shape, l_coords.max(axis=0) + 3)
    l_sl = (slice(int(l_min[0]), int(l_max[0])), slice(int(l_min[1]), int(l_max[1])), slice(int(l_min[2]), int(l_max[2])))
    skel_sub = skeletonize(lumen_bin[l_sl])
    pts = np.argwhere(skel_sub)
    if len(pts) == 0:
        return []
    pts = pts + l_min[None, :]

    sp = np.array(spacing_zyx, dtype=np.float64)
    pts_mm = pts * sp
    vol_shape = lumen_bin.shape

    # Precompute 2D sampling grid in mm
    grid_step_mm = float(min(spacing_zyx))
    half_w = cfg.cross_section_half_width_mm
    coords_1d = np.arange(-half_w, half_w + 1e-6, grid_step_mm)
    gu, gv = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    center_rc = (len(coords_1d) // 2, len(coords_1d) // 2)
    px_area_mm2 = grid_step_mm * grid_step_mm

    # Precompute angular sectors (12 x 30 deg) around the cross-section center
    angles = np.mod(np.arctan2(gv, gu), 2.0 * np.pi)
    sector_idx = np.clip(np.floor(angles / (2.0 * np.pi / 12.0)).astype(np.int32), 0, 11)

    sampled_rows: List[Dict[str, Any]] = []
    seg_vals = icasx_labels[pts[:, 0], pts[:, 1], pts[:, 2]]
    struct_2d = np.ones((3, 3), dtype=int)

    for seg_id in np.unique(seg_vals):
        if seg_id <= 0:
            continue
        seg_mask = seg_vals == seg_id
        seg_pts = pts[seg_mask]
        seg_pts_mm = pts_mm[seg_mask]
        if len(seg_pts) < 3:
            continue

        # Sort roughly along dominant principal axis for deterministic stepping
        centered = seg_pts_mm - seg_pts_mm.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        order = np.argsort(centered @ vh[0])
        seg_pts = seg_pts[order]
        seg_pts_mm = seg_pts_mm[order]

        for i in range(1, len(seg_pts) - 1, cfg.cross_section_sample_step):
            p_vox = seg_pts[i]
            p_mm = seg_pts_mm[i]
            dists2 = np.sum((seg_pts_mm - p_mm) ** 2, axis=1)
            local = seg_pts_mm[dists2 <= 2.5 ** 2]
            if len(local) < 3:
                tangent = seg_pts_mm[min(i + 1, len(seg_pts_mm) - 1)] - seg_pts_mm[max(i - 1, 0)]
            else:
                lc = local - local.mean(axis=0)
                _, _, lvh = np.linalg.svd(lc, full_matrices=False)
                tangent = lvh[0]
            if np.linalg.norm(tangent) < 1e-6:
                continue

            u_mm, v_mm = _orthonormal_basis(tangent)
            phys_offsets = gu[..., None] * u_mm + gv[..., None] * v_mm
            sample_vox = np.rint((p_mm[None, None, :] + phys_offsets) / sp[None, None, :]).astype(np.int32)
            in_bounds = (
                (sample_vox[..., 0] >= 0) & (sample_vox[..., 0] < vol_shape[0])
                & (sample_vox[..., 1] >= 0) & (sample_vox[..., 1] < vol_shape[1])
                & (sample_vox[..., 2] >= 0) & (sample_vox[..., 2] < vol_shape[2])
            )
            iz = np.clip(sample_vox[..., 0], 0, vol_shape[0] - 1)
            iy = np.clip(sample_vox[..., 1], 0, vol_shape[1] - 1)
            ix = np.clip(sample_vox[..., 2], 0, vol_shape[2] - 1)

            lum_slice = lumen_bin[iz, iy, ix] & in_bounds
            if not lum_slice[center_rc]:
                continue

            sl_lbl, _ = cc_label(lum_slice, structure=struct_2d)
            center_lbl = sl_lbl[center_rc]
            if center_lbl == 0:
                continue
            lum_central = sl_lbl == center_lbl

            wall_slice = wall_bin[iz, iy, ix] & in_bounds
            comb_lbl, _ = cc_label(lum_central | wall_slice, structure=struct_2d)
            wall_central = wall_slice & (comb_lbl == comb_lbl[center_rc])

            lum_area = float(np.sum(lum_central) * px_area_mm2)
            wall_area = float(np.sum(wall_central) * px_area_mm2)
            pb = float(wall_area / (wall_area + lum_area)) if (wall_area + lum_area) > 0 else 0.0

            if np.any(wall_central):
                ring_comp = len(np.unique(sector_idx[wall_central])) / 12.0
            else:
                ring_comp = 0.0

            sampled_rows.append(
                {
                    "segment_id": int(seg_id),
                    "vessel": SEGMENT_TO_VESSEL.get(int(seg_id), "Other"),
                    "z": int(p_vox[0]),
                    "y": int(p_vox[1]),
                    "x": int(p_vox[2]),
                    "lumen_area_mm2": lum_area,
                    "wall_area_mm2": wall_area,
                    "plaque_burden": pb,
                    "ring_completeness": ring_comp,
                }
            )
    return sampled_rows


def step4_validate_and_step5_metrics(
    case_id: int,
    ct_arr: np.ndarray,
    lumen_bin: np.ndarray,
    wall_bin: np.ndarray,
    icasx_labels: np.ndarray,
    ostium_unknown: np.ndarray,
    dist_from_lumen: np.ndarray,
    nearest_seg: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    step1_meta: Dict[str, Any],
    step2_meta: Dict[str, Any],
    step3_meta: Dict[str, Any],
    cfg: PipelineConfig,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Step 4 (Validation) and Step 5 (Plaque analysis per case, vessel, segment)."""
    voxel_vol_mm3 = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])

    # Thickness map on outer boundary of wall (true local wall thickness)
    if np.any(wall_bin):
        wall_outer_surface = wall_bin & (~binary_erosion(wall_bin, structure=_STRUCT_6))
        outer_dists = dist_from_lumen[wall_outer_surface]
        all_wall_dists = dist_from_lumen[wall_bin]
        thick_median = float(np.median(outer_dists))
        thick_mean = float(np.mean(outer_dists))
        thick_p95 = float(np.percentile(outer_dists, 95))
        thick_max = float(np.max(outer_dists))
        leakage_frac = float(np.mean(all_wall_dists > cfg.max_p95_thickness_mm))
    else:
        thick_median = thick_mean = thick_p95 = thick_max = 0.0
        leakage_frac = 0.0

    # Zero-thickness fraction: lumen surface voxels (excluding ostium unknown) with no adjacent wall
    lumen_surface = lumen_bin & (~binary_erosion(lumen_bin, structure=_STRUCT_6))
    if np.any(ostium_unknown):
        lumen_surface_eval = lumen_surface & (~ostium_unknown)
    else:
        lumen_surface_eval = lumen_surface
    wall_dil = binary_dilation(wall_bin, structure=_STRUCT_26)
    if np.any(lumen_surface_eval):
        zero_thickness_frac = float(np.mean(~wall_dil[lumen_surface_eval]))
    else:
        zero_thickness_frac = 1.0

    # HU check inside wall
    lumen_hu_med = step2_meta["lumen_hu_median"]
    if np.any(wall_bin):
        wall_hu = ct_arr[wall_bin]
        hu_mean = float(np.mean(wall_hu))
        hu_median = float(np.median(wall_hu))
        hu_p90 = float(np.percentile(wall_hu, 90))
        contrast_band_low = max(200.0, 0.75 * lumen_hu_med)
        contrast_band_high = max(contrast_band_low + 150.0, 1.30 * lumen_hu_med)
        contrast_hu_frac = float(
            np.mean((wall_hu >= contrast_band_low) & (wall_hu <= contrast_band_high))
        )

        # Plaque classification by HU (Step 5)
        lap_mask = wall_hu < cfg.lap_upper_hu
        ncp_mask = (wall_hu >= cfg.lap_upper_hu) & (wall_hu < cfg.calc_lower_hu)
        calc_mask = wall_hu >= cfg.calc_lower_hu

        lap_frac = float(np.mean(lap_mask))
        ncp_frac = float(np.mean(ncp_mask))
        calc_frac = float(np.mean(calc_mask))
        lap_vol = float(np.sum(lap_mask) * voxel_vol_mm3)
        ncp_vol = float(np.sum(ncp_mask) * voxel_vol_mm3)
        calc_vol = float(np.sum(calc_mask) * voxel_vol_mm3)
    else:
        hu_mean = hu_median = hu_p90 = contrast_hu_frac = 0.0
        lap_frac = ncp_frac = calc_frac = 0.0
        lap_vol = ncp_vol = calc_vol = 0.0

    # Cross-sectional sampling along centerline (Steps 3, 4, 5)
    cs_rows = _sample_cross_sections(lumen_bin, wall_bin, icasx_labels, spacing_zyx, cfg)
    if cs_rows:
        ring_comp_mean = float(np.mean([r["ring_completeness"] for r in cs_rows]))
        ring_comp_median = float(np.median([r["ring_completeness"] for r in cs_rows]))
        cs_wall_area_mean = float(np.mean([r["wall_area_mm2"] for r in cs_rows]))
        cs_lumen_area_mean = float(np.mean([r["lumen_area_mm2"] for r in cs_rows]))
        cs_pb_mean = float(np.mean([r["plaque_burden"] for r in cs_rows]))
    else:
        ring_comp_mean = ring_comp_median = 0.0
        cs_wall_area_mean = cs_lumen_area_mean = cs_pb_mean = 0.0

    wall_vol = float(np.sum(wall_bin) * voxel_vol_mm3)
    lumen_vol = float(np.sum(lumen_bin) * voxel_vol_mm3)
    vol_plaque_burden = float(wall_vol / (wall_vol + lumen_vol)) if (wall_vol + lumen_vol) > 0 else 0.0

    # Step 4 Decision Gate
    failures: List[str] = []
    if step1_meta["containment_score"] < cfg.min_containment_warn:
        failures.append("low_containment")
    if step3_meta["wall_clean_vox"] < cfg.min_wall_voxels:
        failures.append("insufficient_wall_voxels")
    if zero_thickness_frac > cfg.max_zero_thickness_frac:
        failures.append("high_zero_thickness")
    if thick_p95 > cfg.max_p95_thickness_mm or leakage_frac > cfg.max_leakage_frac:
        failures.append("leakage_detected")
    if ring_comp_mean < cfg.min_ring_completeness:
        failures.append("incomplete_ring")
    if contrast_hu_frac > cfg.max_contrast_hu_frac:
        failures.append("high_contrast_hu_blur")

    validation_passed = len(failures) == 0

    case_summary = {
        "case_id": case_id,
        **step1_meta,
        **step2_meta,
        **step3_meta,
        "spacing_z": spacing_zyx[0],
        "spacing_y": spacing_zyx[1],
        "spacing_x": spacing_zyx[2],
        "wall_vol_mm3": wall_vol,
        "lumen_vol_mm3": lumen_vol,
        "volumetric_plaque_burden": vol_plaque_burden,
        "thickness_median_mm": thick_median,
        "thickness_mean_mm": thick_mean,
        "thickness_p95_mm": thick_p95,
        "thickness_max_mm": thick_max,
        "zero_thickness_fraction": zero_thickness_frac,
        "leakage_fraction": leakage_frac,
        "wall_hu_mean": hu_mean,
        "wall_hu_median": hu_median,
        "wall_hu_p90": hu_p90,
        "contrast_hu_fraction": contrast_hu_frac,
        "ring_completeness_mean": ring_comp_mean,
        "ring_completeness_median": ring_comp_median,
        "cs_lumen_area_mean_mm2": cs_lumen_area_mean,
        "cs_wall_area_mean_mm2": cs_wall_area_mean,
        "cs_plaque_burden_mean": cs_pb_mean,
        "n_cross_sections": len(cs_rows),
        "lap_vol_mm3": lap_vol,
        "ncp_vol_mm3": ncp_vol,
        "calc_vol_mm3": calc_vol,
        "lap_fraction": lap_frac,
        "ncp_fraction": ncp_frac,
        "calc_fraction": calc_frac,
        # Quality flags
        "flag_misalignment": step1_meta["containment_score"] < cfg.min_containment_warn,
        "flag_ostium_excluded": step2_meta["ostium_excluded"],
        "flag_zero_thickness": zero_thickness_frac > cfg.max_zero_thickness_frac,
        "flag_leakage_detected": (thick_p95 > cfg.max_p95_thickness_mm) or (leakage_frac > cfg.max_leakage_frac),
        "flag_contrast_blur": contrast_hu_frac > cfg.max_contrast_hu_frac,
        "validation_passed": validation_passed,
        "failure_reasons": ";".join(failures) if failures else "PASS",
    }

    # Per-segment aggregation (Step 5)
    segment_rows: List[Dict[str, Any]] = []
    present_segs = sorted(int(s) for s in np.unique(icasx_labels) if s > 0)
    cs_by_seg: Dict[int, List[Dict[str, Any]]] = {}
    for r in cs_rows:
        cs_by_seg.setdefault(r["segment_id"], []).append(r)

    for seg_id in present_segs:
        seg_lumen = icasx_labels == seg_id
        seg_wall = wall_bin & (nearest_seg == seg_id)
        s_lum_vox = int(np.sum(seg_lumen))
        s_wall_vox = int(np.sum(seg_wall))
        s_lum_vol = s_lum_vox * voxel_vol_mm3
        s_wall_vol = s_wall_vox * voxel_vol_mm3
        s_pb_vol = s_wall_vol / (s_wall_vol + s_lum_vol) if (s_wall_vol + s_lum_vol) > 0 else 0.0

        if s_wall_vox > 0:
            s_hu = ct_arr[seg_wall]
            s_lap = float(np.sum(s_hu < cfg.lap_upper_hu) * voxel_vol_mm3)
            s_ncp = float(np.sum((s_hu >= cfg.lap_upper_hu) & (s_hu < cfg.calc_lower_hu)) * voxel_vol_mm3)
            s_calc = float(np.sum(s_hu >= cfg.calc_lower_hu) * voxel_vol_mm3)
            s_hu_med = float(np.median(s_hu))
            s_thick_med = float(np.median(dist_from_lumen[seg_wall]))
        else:
            s_lap = s_ncp = s_calc = s_hu_med = s_thick_med = 0.0

        s_cs = cs_by_seg.get(seg_id, [])
        segment_rows.append(
            {
                "case_id": case_id,
                "segment_id": seg_id,
                "segment_name": SEGMENT_NAMES.get(seg_id, f"Seg_{seg_id}"),
                "vessel": SEGMENT_TO_VESSEL.get(seg_id, "Other"),
                "lumen_vox": s_lum_vox,
                "wall_vox": s_wall_vox,
                "lumen_vol_mm3": s_lum_vol,
                "wall_vol_mm3": s_wall_vol,
                "volumetric_plaque_burden": s_pb_vol,
                "wall_thickness_median_mm": s_thick_med,
                "wall_hu_median": s_hu_med,
                "lap_vol_mm3": s_lap,
                "ncp_vol_mm3": s_ncp,
                "calc_vol_mm3": s_calc,
                "n_cross_sections": len(s_cs),
                "cs_lumen_area_mean_mm2": float(np.mean([x["lumen_area_mm2"] for x in s_cs])) if s_cs else 0.0,
                "cs_wall_area_mean_mm2": float(np.mean([x["wall_area_mm2"] for x in s_cs])) if s_cs else 0.0,
                "cs_plaque_burden_mean": float(np.mean([x["plaque_burden"] for x in s_cs])) if s_cs else 0.0,
                "ring_completeness_mean": float(np.mean([x["ring_completeness"] for x in s_cs])) if s_cs else 0.0,
                "validation_passed": validation_passed,
            }
        )

    return case_summary, segment_rows, cs_rows


def _compute_bbox(mask: np.ndarray, pad: int = 12) -> Tuple[slice, slice, slice]:
    """Compute padded 3D bounding box slices around foreground voxels."""
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return slice(0, mask.shape[0]), slice(0, mask.shape[1]), slice(0, mask.shape[2])
    mins = np.maximum(0, coords.min(axis=0) - pad)
    maxs = np.minimum(mask.shape, coords.max(axis=0) + pad + 1)
    return (
        slice(int(mins[0]), int(maxs[0])),
        slice(int(mins[1]), int(maxs[1])),
        slice(int(mins[2]), int(maxs[2])),
    )


def process_single_case(
    paths: CasePaths,
    cfg: PipelineConfig,
    wall_out_dir: str,
    excluded_out_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Execute Steps 1-5 on a single paired case and save the output wall mask."""
    ct_img, ct_arr, icas_bin, icasx_labels, step1_meta = step1_align_and_binarise(paths)
    spacing_zyx = tuple(float(s) for s in ct_img.GetSpacing()[::-1])
    lumen_bin = icasx_labels > 0

    # Crop working arrays to padded foreground bbox (~8-10x speedup & lower RAM)
    full_shape = ct_arr.shape
    bbox = _compute_bbox(icas_bin | lumen_bin, pad=12)
    ct_crop = ct_arr[bbox]
    icas_crop = icas_bin[bbox]
    icasx_crop = icasx_labels[bbox]
    lumen_crop = lumen_bin[bbox]

    (
        cleaned_outer,
        ostium_unknown,
        excluded_zones_crop,
        dist_from_lumen,
        nearest_seg,
        step2_meta,
    ) = step2_clean_imagecas(ct_crop, icas_crop, icasx_crop, spacing_zyx, cfg)

    wall_clean_crop, step3_meta = step3_compute_and_clean_residual(
        cleaned_outer, lumen_crop, ostium_unknown, dist_from_lumen, cfg
    )

    case_summary, segment_rows, cs_rows = step4_validate_and_step5_metrics(
        paths.case_id,
        ct_crop,
        lumen_crop,
        wall_clean_crop,
        icasx_crop,
        ostium_unknown,
        dist_from_lumen,
        nearest_seg,
        spacing_zyx,
        step1_meta,
        step2_meta,
        step3_meta,
        cfg,
    )

    # Map cross-section coordinates back to full-volume indices
    z0, y0, x0 = bbox[0].start, bbox[1].start, bbox[2].start
    for r in cs_rows:
        r["z"] += z0
        r["y"] += y0
        r["x"] += x0

    # Save candidate wall mask aligned to full CT grid
    wall_full = np.zeros(full_shape, dtype=np.uint8)
    wall_full[bbox] = wall_clean_crop.astype(np.uint8)

    os.makedirs(wall_out_dir, exist_ok=True)
    wall_img = sitk.GetImageFromArray(wall_full)
    wall_img.CopyInformation(ct_img)
    out_wall_path = os.path.join(wall_out_dir, f"Img_{paths.case_id:03d}_wall.nii.gz")
    sitk.WriteImage(wall_img, out_wall_path, useCompression=True)
    case_summary["wall_mask_path"] = out_wall_path

    if cfg.save_excluded_masks and excluded_out_dir is not None:
        excl_full = np.zeros(full_shape, dtype=np.uint8)
        excl_full[bbox] = excluded_zones_crop.astype(np.uint8)
        os.makedirs(excluded_out_dir, exist_ok=True)
        excl_img = sitk.GetImageFromArray(excl_full)
        excl_img.CopyInformation(ct_img)
        sitk.WriteImage(
            excl_img,
            os.path.join(excluded_out_dir, f"Img_{paths.case_id:03d}_excluded.nii.gz"),
            useCompression=True,
        )

    return case_summary, segment_rows, cs_rows
