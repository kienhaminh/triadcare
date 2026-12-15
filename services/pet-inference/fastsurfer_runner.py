"""FastSurfer native-space T1 segmentation via MNI/AAL3 atlas registration."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from services.common.sitk_registration import configure_mattes_registration

logger = logging.getLogger("fastsurfer_runner")

_ATLAS_DIR = Path(__file__).resolve().parent / "atlas"
_ATLAS_NII = _ATLAS_DIR / "AAL3v1.nii"


class FastSurferError(RuntimeError):
    pass


def run_fastsurfer_segmentation(
    t1_path: Path,
    mni_template_path: Path,
) -> dict[str, np.ndarray]:
    """Segment T1 into cortical and cerebellum masks.

    Returns ``cortical_mask``, ``cerebellum_mask`` (native T1 shape),
    ``mode`` (always ``fallback-atlas``), and ``confidence``.
    """
    t1_img = sitk.ReadImage(str(t1_path), sitk.sitkFloat32)

    logger.info("Executing Fallback Mode: Mapping MNI AAL3 atlas to Native T1 space...")
    try:
        fixed_t1 = t1_img
        moving_mni = sitk.ReadImage(str(mni_template_path), sitk.sitkFloat32)

        init_tx = sitk.CenteredTransformInitializer(
            fixed_t1, moving_mni, sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )

        reg = configure_mattes_registration(number_of_iterations=150)
        reg.SetInitialTransform(init_tx, inPlace=False)

        final_tx = reg.Execute(fixed_t1, moving_mni)
        metric_val = reg.GetMetricValue()

        # atlas is in the same coordinate space as the MNI template
        atlas_img = sitk.ReadImage(str(_ATLAS_NII), sitk.sitkUInt16)

        # nearest-neighbor keeps AAL3 label integers intact
        resampled_atlas = sitk.Resample(
            atlas_img, fixed_t1, final_tx, sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt16
        )
        atlas_arr = sitk.GetArrayFromImage(resampled_atlas).astype(np.int32)

        # AAL3 cerebellum IDs
        cerebellum_labels = [
            37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54
        ]
        # AAL3 cortical composite: frontal, parietal, temporal, precuneus
        cortical_labels = [
            5, 6, 61, 62, 67, 68, 85, 86
        ]

        cortical_mask = np.isin(atlas_arr, cortical_labels)
        cerebellum_mask = np.isin(atlas_arr, cerebellum_labels)

        # heuristic confidence from the registration metric, not a validated accuracy score
        raw = abs(metric_val)
        confidence = max(0.0, min(1.0, raw))

        return {
            "cortical_mask": cortical_mask,
            "cerebellum_mask": cerebellum_mask,
            "mode": "fallback-atlas",
            "confidence": confidence,
        }

    except Exception as exc:
        raise FastSurferError(f"Fallback segmentation pipeline failed: {exc}") from exc
