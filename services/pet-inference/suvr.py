"""Native-space AV45 SUVR: cortical composite / whole cerebellum.

Masks come from FastSurfer on the subject's T1. Not MNI/AAL3, not PVC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk


class SuvrError(RuntimeError):
    pass


def compute_suvr_with_masks(
    pet_in_t1_path: Path,
    cortical_mask: np.ndarray,
    cerebellum_mask: np.ndarray,
) -> dict[str, float]:
    pet_img = sitk.ReadImage(str(pet_in_t1_path), sitk.sitkFloat32)
    pet_arr = sitk.GetArrayFromImage(pet_img)

    if not cerebellum_mask.any() or not cortical_mask.any():
        raise SuvrError("Cerebellum or Cortical target mask is empty -- segmentation failed.")

    reference_mean = float(pet_arr[cerebellum_mask].mean())
    target_mean = float(pet_arr[cortical_mask].mean())
    if reference_mean <= 0:
        raise SuvrError(f"Reference-region mean uptake is non-positive ({reference_mean}) -- cannot compute ratio.")

    return {
        "suvr": target_mean / reference_mean,
        "reference_region_mean_uptake": reference_mean,
        "cortical_target_mean_uptake": target_mean,
    }

