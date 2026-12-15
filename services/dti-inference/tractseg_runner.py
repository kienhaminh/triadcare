"""TractSeg native-space cingulum segmentation via MNI box registration."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from services.common.sitk_registration import configure_mattes_registration

logger = logging.getLogger("tractseg_runner")

# MNI physical mm (not voxels), WM dorsal to the splenium (Wakana 2004)
_CINGULUM_BOX_MM = ((-10.0, -45.0, 15.0), (10.0, -25.0, 35.0))


class TractSegError(RuntimeError):
    pass


def run_tractseg_segmentation(
    fa_path: Path,
    b0_path: Path,
    mni_template_path: Path,
) -> dict[str, np.ndarray]:
    """Segment the cingulum bundle in native diffusion space.

    Returns ``cingulum_mask`` (FA-map shape), ``mode``
    (always ``fallback-atlas``), and ``confidence``.
    """
    logger.info("Executing Fallback Mode: Mapping MNI Cingulum search box to Native space...")
    try:
        fixed_mni = sitk.ReadImage(str(mni_template_path), sitk.sitkFloat32)
        moving_b0 = sitk.ReadImage(str(b0_path), sitk.sitkFloat32)

        init_tx = sitk.CenteredTransformInitializer(
            fixed_mni, moving_b0, sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )

        reg = configure_mattes_registration(number_of_iterations=150)
        reg.SetInitialTransform(init_tx, inPlace=False)

        tx = reg.Execute(fixed_mni, moving_b0)
        metric_val = reg.GetMetricValue()

        mni_arr = sitk.GetArrayFromImage(fixed_mni)
        mni_mask_arr = np.zeros_like(mni_arr, dtype=np.uint8)

        mni_mask_img = sitk.GetImageFromArray(mni_mask_arr)
        mni_mask_img.CopyInformation(fixed_mni)

        idx1 = mni_mask_img.TransformPhysicalPointToIndex(_CINGULUM_BOX_MM[0])
        idx2 = mni_mask_img.TransformPhysicalPointToIndex(_CINGULUM_BOX_MM[1])
        xlo, xhi = sorted((idx1[0], idx2[0]))
        ylo, yhi = sorted((idx1[1], idx2[1]))
        zlo, zhi = sorted((idx1[2], idx2[2]))

        # sitk array is a copy; rebuild the Image after writing
        mni_mask_arr_write = sitk.GetArrayFromImage(mni_mask_img)
        mni_mask_arr_write[zlo:zhi, ylo:yhi, xlo:xhi] = 1

        mni_mask_img_final = sitk.GetImageFromArray(mni_mask_arr_write)
        mni_mask_img_final.CopyInformation(fixed_mni)

        # nearest-neighbor keeps the resampled mask binary (0/1)
        resampled_mask = sitk.Resample(
            mni_mask_img_final, moving_b0, tx, sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt8
        )
        native_mask_arr = sitk.GetArrayFromImage(resampled_mask).astype(bool)

        confidence = max(0.0, min(1.0, abs(metric_val)))

        return {
            "cingulum_mask": native_mask_arr,
            "mode": "fallback-atlas",
            "confidence": confidence,
        }

    except Exception as exc:
        raise TractSegError(f"Fallback DTI segmentation pipeline failed: {exc}") from exc
