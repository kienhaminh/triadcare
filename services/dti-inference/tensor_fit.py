"""Single-tensor FA via dipy. No tractography, no crossing-fiber model."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst import dti
from dipy.segment.mask import median_otsu


class TensorFitError(RuntimeError):
    pass


def fit_fa_map(nifti_path: Path, bval_path: Path, bvec_path: Path) -> Path:
    """Write an FA NIfTI on the same affine/grid as the input DWI."""
    img = nib.load(nifti_path)
    data = img.get_fdata()
    if data.ndim != 4:
        raise TensorFitError(
            f"Expected a 4D diffusion-weighted volume, got shape {data.shape} "
            f"for {nifti_path} -- this series does not look like a DTI acquisition."
        )

    bvals = np.loadtxt(bval_path)
    bvecs = np.loadtxt(bvec_path).T
    if bvals.shape[0] != data.shape[3] or bvecs.shape[0] != data.shape[3]:
        raise TensorFitError(
            f"Gradient table size ({bvals.shape[0]} bvals, {bvecs.shape[0]} bvecs) "
            f"does not match the DWI volume count ({data.shape[3]}) for {nifti_path}."
        )
    b0_indices = np.where(bvals == 0)[0]
    if b0_indices.size == 0:
        raise TensorFitError(f"No b=0 volume found in {bval_path} -- cannot mask or normalize.")

    gtab = gradient_table(bvals, bvecs=bvecs)
    masked_data, mask = median_otsu(data, vol_idx=[int(b0_indices[0])], numpass=1)
    if not mask.any():
        raise TensorFitError(f"Brain mask is empty for {nifti_path} -- median_otsu found no tissue.")

    tenmodel = dti.TensorModel(gtab)
    tenfit = tenmodel.fit(masked_data, mask=mask)

    fa = dti.fractional_anisotropy(tenfit.evals)
    fa = np.nan_to_num(np.clip(fa, 0.0, 1.0), nan=0.0)

    fa_path = nifti_path.with_name(nifti_path.name.replace(".nii.gz", "_fa.nii.gz"))
    nib.save(nib.Nifti1Image(fa.astype(np.float32), img.affine), fa_path)
    return fa_path
