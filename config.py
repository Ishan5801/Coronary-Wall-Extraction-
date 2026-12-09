"""Configuration and dataset pairing for Coronary Wall Mask Extraction."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

ICAS_MASK_DIR = r"D:\AICOE- Ishan\Codes\data\ICAS\masks"
ICAS_CT_DIR = r"D:\AICOE- Ishan\Codes\data\ICAS\ct_volumes"
ICASX_MASK_DIR = r"C:\Imagecas-X labels"

OUTPUT_ROOT = r"D:\AICOE- Ishan\Codes\wall_extraction"
WALL_MASK_DIR = os.path.join(OUTPUT_ROOT, "wall_masks")
EXCLUDED_MASK_DIR = os.path.join(OUTPUT_ROOT, "excluded_masks")
REPORTS_DIR = os.path.join(OUTPUT_ROOT, "reports")
PILOT_QA_DIR = os.path.join(OUTPUT_ROOT, "pilot_qa_plots")

# Standard SCCT 18-segment coronary artery nomenclature used in ImageCAS-X
SEGMENT_NAMES: Dict[int, str] = {
    1: "pRCA",
    2: "mRCA",
    3: "dRCA",
    4: "R-PDA",
    5: "LM",
    6: "pLAD",
    7: "mLAD",
    8: "dLAD",
    9: "D1",
    10: "D2",
    11: "pLCx",
    12: "OM1",
    13: "dLCx",
    14: "OM2",
    15: "L-PDA",
    16: "R-PLB",
    17: "Ramus",
    18: "L-PLB",
}

SEGMENT_TO_VESSEL: Dict[int, str] = {
    1: "RCA", 2: "RCA", 3: "RCA", 4: "RCA", 16: "RCA",
    5: "LM",
    6: "LAD", 7: "LAD", 8: "LAD", 9: "LAD", 10: "LAD",
    11: "LCx", 12: "LCx", 13: "LCx", 14: "LCx", 15: "LCx", 17: "LCx", 18: "LCx",
}


@dataclass
class PipelineConfig:
    """Tunable parameters for Steps 1-5 of the wall extraction plan."""
    # Step 1: containment / alignment thresholds
    min_containment_warn: float = 0.70

    # Step 2: distance gate & non-coronary exclusion
    max_wall_dist_mm: float = 2.0
    ostium_segments: Tuple[int, ...] = (1, 5)
    ostium_zone_radius_mm: float = 1.5
    aorta_thickness_cap_mm: float = 1.8
    # Contrast leakage suppression for thick outer blobs touching atrium/veins
    contrast_ratio_thresh: float = 0.75
    contrast_min_hu: float = 220.0
    contrast_blob_dist_mm: float = 1.2

    # Step 3: residual cleaning
    min_wall_component_voxels: int = 12
    apply_thin_spur_pruning: bool = True

    # Step 4: validation gate thresholds
    min_wall_voxels: int = 1000
    max_zero_thickness_frac: float = 0.35
    max_p95_thickness_mm: float = 2.2
    max_leakage_frac: float = 0.10
    min_ring_completeness: float = 0.55
    max_contrast_hu_frac: float = 0.30

    # Step 5: HU plaque classification thresholds (Hounsfield Units)
    lap_upper_hu: float = 30.0
    calc_lower_hu: float = 130.0
    cross_section_sample_step: int = 5
    cross_section_half_width_mm: float = 4.0

    # Runtime options
    save_excluded_masks: bool = False
    workers: int = 16
    segment_names: Dict[int, str] = field(default_factory=lambda: dict(SEGMENT_NAMES))


@dataclass
class CasePaths:
    case_id: int
    icas_mask: str
    icasx_mask: str
    ct_volume: str


def discover_paired_cases(
    icas_dir: str = ICAS_MASK_DIR,
    ct_dir: str = ICAS_CT_DIR,
    icasx_dir: str = ICASX_MASK_DIR,
) -> Tuple[List[CasePaths], Dict[str, List[int]]]:
    """Match ImageCAS, CT volumes, and ImageCAS-X masks by integer case number."""
    icas_map: Dict[int, str] = {}
    for fname in os.listdir(icas_dir):
        m = re.match(r"^Img_(\d+)_Image\.nii\.gz$", fname)
        if m:
            icas_map[int(m.group(1))] = os.path.join(icas_dir, fname)

    ct_map: Dict[int, str] = {}
    for fname in os.listdir(ct_dir):
        m = re.match(r"^Img_(\d+)_0000\.nii\.gz$", fname)
        if m:
            ct_map[int(m.group(1))] = os.path.join(ct_dir, fname)

    icasx_map: Dict[int, str] = {}
    for fname in os.listdir(icasx_dir):
        m = re.match(r"^(\d+)\.coronary\.nii\.gz$", fname)
        if m:
            icasx_map[int(m.group(1))] = os.path.join(icasx_dir, fname)

    common_ids = sorted(set(icas_map) & set(ct_map) & set(icasx_map))
    paired = [
        CasePaths(
            case_id=cid,
            icas_mask=icas_map[cid],
            icasx_mask=icasx_map[cid],
            ct_volume=ct_map[cid],
        )
        for cid in common_ids
    ]
    unmatched = {
        "icasx_missing_in_icas": sorted(set(icasx_map) - set(icas_map)),
        "icasx_missing_in_ct": sorted(set(icasx_map) - set(ct_map)),
        "icas_missing_in_icasx": sorted(set(icas_map) - set(icasx_map)),
    }
    return paired, unmatched
