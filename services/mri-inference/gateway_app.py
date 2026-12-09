"""Authenticated MRI gateway. Clients get only this URL and a token, never a data path."""

from __future__ import annotations

import io
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

from services.common.gateway import (
    build_gateway_app,
    parse_allowed_case_ids,
    require_allowed_case,
    run_gateway,
)
from mcp_server import invoke_mri_analysis, mcp
from services.common.series import SeriesNotFoundError, find_series_dir, series_nifti

_DATA_ROOT = Path(os.environ.get("MRI_DATA_ROOT", "/data/dlbs"))
_ALLOWED_CASE_IDS = parse_allowed_case_ids()


def _require_allowed_case(case_id: str) -> str:
    return require_allowed_case(case_id, _ALLOWED_CASE_IDS)


def _register_preview_routes(app: FastAPI) -> None:
    def _load_preview(case_id: str, axis: int, index: int | None) -> bytes:
        try:
            nifti_path = series_nifti(find_series_dir(case_id, _DATA_ROOT))
        except SeriesNotFoundError as exc:
            raise HTTPException(status_code=404, detail="study not available") from exc

        volume = np.asarray(nib.load(str(nifti_path)).get_fdata(), dtype=np.float32)

        if volume.ndim != 3:
            raise HTTPException(status_code=422, detail="study is not a 3D MRI volume")
        if axis not in (0, 1, 2):
            raise HTTPException(status_code=422, detail="axis must be 0, 1, or 2")

        slice_count = volume.shape[axis]
        slice_index = slice_count // 2 if index is None else index
        if slice_index < 0 or slice_index >= slice_count:
            raise HTTPException(status_code=422, detail="slice index out of range")

        image_slice = np.take(volume, slice_index, axis=axis)
        finite = image_slice[np.isfinite(image_slice)]
        if finite.size == 0:
            raise HTTPException(status_code=422, detail="study contains no finite pixels")
        low, high = np.percentile(finite, (1, 99))
        if high <= low:
            high = low + 1.0
        pixels = np.clip((image_slice - low) / (high - low) * 255.0, 0, 255)
        pixels = np.nan_to_num(pixels, nan=0.0).astype(np.uint8)
        image = Image.fromarray(np.rot90(pixels))

        output = io.BytesIO()
        image.save(output, format="PNG", optimize=True)
        return output.getvalue()

    @app.get("/v1/studies/{case_id}/preview")
    def preview(case_id: str, axis: int = 2, index: int | None = None):
        allowed_case_id = _require_allowed_case(case_id)
        payload = _load_preview(allowed_case_id, axis, index)
        return StreamingResponse(io.BytesIO(payload), media_type="image/png")


app = build_gateway_app(
    title="Local MRI Imaging Gateway",
    analyze_fn=invoke_mri_analysis,
    modality="brain-mri",
    env_prefix="MRI",
    mcp=mcp,
    extra_routes=_register_preview_routes,
)


if __name__ == "__main__":
    run_gateway(app, env_prefix="MRI", port=8101)
