"""PET AV45 SUVR MCP server.

Reads one static DLBS AV45 NIfTI series and the paired T1 of the same subject
(``t1_case_id``, else the ``PET_T1_PAIRS`` entry).
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from registration import RegistrationError, register_pet_to_t1
from services.common.series import SeriesNotFoundError, copy_series, find_series_dir
from suvr import SuvrError, compute_suvr_with_masks
from fastsurfer_runner import FastSurferError, run_fastsurfer_segmentation

mcp = FastMCP(
    "pet-inference",
    host=os.environ.get("PET_MCP_HOST", "0.0.0.0"),
    port=int(os.environ.get("PET_MCP_PORT", "8102")),
)

_DATA_ROOT = Path(os.environ.get("PET_DATA_ROOT", "/data/dlbs"))
_MNI_TEMPLATE_PATH = Path(__file__).resolve().parent / "atlas" / "mni152_t1_2mm.nii.gz"


def _paired_t1_case_id(pet_case_id: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    needle = pet_case_id.strip().upper()
    for item in os.environ.get("PET_T1_PAIRS", "").split(","):
        if ":" not in item:
            continue
        pet_id, t1_id = (part.strip().upper() for part in item.split(":", 1))
        if pet_id == needle and t1_id:
            return t1_id
    raise ValueError(f"No paired T1 is configured for PET case_id {pet_case_id!r}")


@mcp.tool()
def invoke_pet_analysis(
    patient_id: str,
    case_id: str,
    modality: str = "brain-pet",
    tracer: str = "av45",
    t1_case_id: str | None = None,
) -> dict:
    """AV45 SUVR finding for one PET series.

    ``case_id`` is the PET image id; ``t1_case_id`` is the paired T1.
    Raises on failure; never fabricate a result.
    """
    if tracer != "av45":
        raise ValueError(
            f"Unsupported PET tracer {tracer!r}: only 'av45' (amyloid) is "
            f"implemented in v1 -- refusing to guess a reference region for "
            f"any other tracer (see suvr.py)."
        )

    try:
        pet_series_dir = find_series_dir(case_id, _DATA_ROOT)
    except SeriesNotFoundError as exc:
        raise ValueError(f"Unknown PET case_id {case_id!r}: {exc}") from exc

    resolved_t1_id = _paired_t1_case_id(case_id, t1_case_id)
    try:
        t1_series_dir = find_series_dir(resolved_t1_id, _DATA_ROOT)
    except SeriesNotFoundError as exc:
        raise ValueError(f"Unknown paired T1 case_id {resolved_t1_id!r}: {exc}") from exc

    try:
        pet_nifti = copy_series(pet_series_dir, prefix="pet_")
        t1_nifti = copy_series(t1_series_dir, prefix="pet_t1_")
    except SeriesNotFoundError as exc:
        raise RuntimeError(f"Series load failed for {case_id!r}: {exc}") from exc

    try:
        seg_res = run_fastsurfer_segmentation(t1_nifti, _MNI_TEMPLATE_PATH)
    except FastSurferError as exc:
        raise RuntimeError(f"FastSurfer segmentation failed for {case_id!r}: {exc}") from exc

    try:
        pet_in_t1, reg_confidence = register_pet_to_t1(pet_nifti, t1_nifti)
    except RegistrationError as exc:
        raise RuntimeError(f"PET-to-T1 registration failed for {case_id!r}: {exc}") from exc

    try:
        suvr_result = compute_suvr_with_masks(
            pet_in_t1,
            seg_res["cortical_mask"],
            seg_res["cerebellum_mask"],
        )
    except SuvrError as exc:
        raise RuntimeError(f"SUVR computation failed for {case_id!r}: {exc}") from exc

    suvr = suvr_result["suvr"]
    combined_confidence = (reg_confidence + seg_res["confidence"]) / 2.0
    mode_str = (
        "FastSurfer deep-learning native-space segmentation"
        if seg_res["mode"] == "deep-learning"
        else "Fallback MNI-to-Native AAL3 registration"
    )

    return {
        "case_id": case_id,
        "modality": modality,
        "region_labels": ["cortical_composite", "whole_cerebellum"],
        "volume_stats": {
            "suvr": suvr,
            "reference_region_mean_uptake": suvr_result["reference_region_mean_uptake"],
            "cortical_target_mean_uptake": suvr_result["cortical_target_mean_uptake"],
        },
        "slice_dim": 2,
        "representative_slice_index": 0,
        "summary": (
            f"AV45 amyloid PET SUVR (research estimate, not clinically validated): "
            f"{suvr:.3f} (cortical composite / whole cerebellum, FastSurfer-v1 native ROIs). "
            f"Computed via {mode_str} (SimpleITK rigid registration of PET to T1 MRI, "
            f"not MNI template warping) and NOT partial-volume-corrected "
            f"-- in atrophied tissue this can bias the value more than "
            f"segmentation/registration imprecision does. Do not compare this value against "
            f"published amyloid-positivity thresholds (e.g. SUVR > 1.21): those "
            f"cutoffs are calibrated to FreeSurfer-based processing pipelines "
            f"with a different ROI convention than this FastSurfer-based one. Confidence reflects segmentation/registration/pipeline "
            f"reliability, not clinical significance of the finding."
        ),
        "confidence": combined_confidence,
        "patient_id": patient_id,
        "requested_modality": modality,
        "model_version": "fastsurfer-v1",
    }


if __name__ == "__main__":
    transport = os.environ.get("PET_MCP_TRANSPORT", "sse")
    mcp.run(transport=transport)
