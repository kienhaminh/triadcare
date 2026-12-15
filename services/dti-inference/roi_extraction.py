"""Cingulum mean FA in a native-space mask, restricted to FA > 0.3 (WM)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

_FA_WM_THRESHOLD = 0.3


class RoiExtractionError(RuntimeError):
    pass


def cingulum_mean_fa_with_mask(
    fa_path: Path,
    cingulum_mask: np.ndarray,
) -> dict[str, float]:
    """Compute mean FA within the TractSeg-segmented native-space Cingulum bundle."""
    fa_img = sitk.ReadImage(str(fa_path), sitk.sitkFloat32)
    fa_arr = sitk.GetArrayFromImage(fa_img)

    if fa_arr.shape != cingulum_mask.shape:
        raise RoiExtractionError(
            f"FA volume shape {fa_arr.shape} does not match Cingulum mask shape {cingulum_mask.shape}"
        )

    wm_mask = (fa_arr > _FA_WM_THRESHOLD) & cingulum_mask
    if not wm_mask.any():
        raise RoiExtractionError(
            f"No voxels above the FA>{_FA_WM_THRESHOLD} white-matter threshold within the segmented Cingulum mask."
        )

    return {
        "fa_cingulum": float(np.mean(fa_arr[wm_mask])),
        "cingulum_roi_voxel_count": float(wm_mask.sum()),
    }

