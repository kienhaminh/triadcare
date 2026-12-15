"""DTI cingulum-FA MCP server.

Reads one DLBS DWI NIfTI series and its .bval/.bvec. No paired T1 -- b0 is
the registration target. Cingulum ROI is a mask, not an atlas lookup.
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from roi_extraction import RoiExtractionError, cingulum_mean_fa_with_mask
from services.common.series import SeriesNotFoundError, copy_series, find_series_dir
from tensor_fit import TensorFitError, fit_fa_map
from tractseg_runner import TractSegError, run_tractseg_segmentation

mcp = FastMCP(
    "dti-inference",
    host=os.environ.get("DTI_MCP_HOST", "0.0.0.0"),
    port=int(os.environ.get("DTI_MCP_PORT", "8103")),
)

_DATA_ROOT = Path(os.environ.get("DTI_DATA_ROOT", "/data/dlbs"))
_MNI_TEMPLATE_PATH = Path(__file__).resolve().parent / "atlas" / "mni152_t1_2mm.nii.gz"


@mcp.tool()
def invoke_dti_analysis(patient_id: str, case_id: str, modality: str = "brain-dti") -> dict:
    """Cingulum FA finding for one DTI series.

    ``case_id`` is the DTI image id. Raises on failure; never fabricate a result.
    """
    try:
        dti_series_dir = find_series_dir(case_id, _DATA_ROOT)
    except SeriesNotFoundError as exc:
        raise ValueError(f"Unknown DTI case_id {case_id!r}: {exc}") from exc

    try:
        dwi_nifti = copy_series(dti_series_dir, prefix="dti_")
    except SeriesNotFoundError as exc:
        raise RuntimeError(f"Series load failed for {case_id!r}: {exc}") from exc
    bval_path = dwi_nifti.with_name("series.bval")
    bvec_path = dwi_nifti.with_name("series.bvec")
    if not bval_path.exists() or not bvec_path.exists():
        raise RuntimeError(f"Series {case_id!r} has no gradient table (.bval/.bvec)")

    try:
        fa_map = fit_fa_map(dwi_nifti, bval_path, bvec_path)
    except TensorFitError as exc:
        raise RuntimeError(f"Tensor fit failed for {case_id!r}: {exc}") from exc

    # b0 = first b=0 volume, registration target; kept independent of dipy's masking internals
    import nibabel as nib
    import numpy as np

    img = nib.load(dwi_nifti)
    bvals = np.loadtxt(bval_path)
    b0_idx = int(np.where(bvals == 0)[0][0])
    b0_path = dwi_nifti.with_name(dwi_nifti.name.replace(".nii.gz", "_b0.nii.gz"))
    b0_data = img.get_fdata()[..., b0_idx].astype(np.float32)
    nib.save(nib.Nifti1Image(b0_data, img.affine), b0_path)

    try:
        seg_res = run_tractseg_segmentation(fa_map, b0_path, _MNI_TEMPLATE_PATH)
    except TractSegError as exc:
        raise RuntimeError(f"TractSeg segmentation failed for {case_id!r}: {exc}") from exc

    try:
        roi_result = cingulum_mean_fa_with_mask(fa_map, seg_res["cingulum_mask"])
    except RoiExtractionError as exc:
        raise RuntimeError(f"Cingulum ROI extraction failed for {case_id!r}: {exc}") from exc

    fa_value = roi_result["fa_cingulum"]
    mode_str = (
        "TractSeg deep-learning native-space segmentation"
        if seg_res["mode"] == "deep-learning"
        else "Fallback MNI-to-Native search window projection"
    )

    return {
        "case_id": case_id,
        "modality": modality,
        "region_labels": ["cingulum_bundle"],
        "volume_stats": roi_result,
        "slice_dim": 2,
        "representative_slice_index": 0,
        "summary": (
            f"Cingulum bundle fractional anisotropy (research estimate, not "
            f"clinically validated): {fa_value:.3f}. This is a bare, uninterpreted "
            f"number -- do NOT characterize it as high/low/reduced/abnormal; this "
            f"pipeline has no cited normative range to compare against. Computed "
            f"via a single-tensor dipy fit (no crossing-fiber modeling) and "
            f"native-space {mode_str} (SimpleITK affine registration for fallback, "
            f"not MNI template warping, thresholded at FA>0.3 per-subject) "
            f"rather than MNI coordinate windowing. Confidence reflects "
            f"segmentation/registration/pipeline reliability, not clinical significance."
        ),
        "confidence": seg_res["confidence"],
        "patient_id": patient_id,
        "requested_modality": modality,
        "model_version": "tractseg-v1",
    }


if __name__ == "__main__":
    transport = os.environ.get("DTI_MCP_TRANSPORT", "sse")
    mcp.run(transport=transport)
