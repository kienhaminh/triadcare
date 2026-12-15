"""PET->T1 rigid/affine registration (SimpleITK, not ANTsPy/SyN).

Affine-only is a speed/accuracy tradeoff; Clinica pet-linear is also affine.
Mattes MI is a heuristic confidence, not a validated accuracy score.
"""

from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk

from services.common.sitk_registration import configure_mattes_registration


class RegistrationError(RuntimeError):
    pass


def _run_registration(
    fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform
) -> tuple[sitk.Transform, float]:
    reg = configure_mattes_registration(number_of_iterations=200)
    reg.SetInitialTransform(transform, inPlace=False)
    final_tx = reg.Execute(fixed, moving)
    return final_tx, reg.GetMetricValue()


def register_pet_to_t1(pet_path: Path, t1_path: Path) -> tuple[Path, float]:
    """Register a static PET volume rigidly to its subject's own T1 MRI.

    Returns the path to the PET volume resampled into the T1 native space,
    plus the Mattes MI registration metric as a confidence value.
    """
    fixed_t1 = sitk.ReadImage(str(t1_path), sitk.sitkFloat32)
    moving_pet = sitk.ReadImage(str(pet_path), sitk.sitkFloat32)

    init_pet_t1 = sitk.CenteredTransformInitializer(
        fixed_t1, moving_pet, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    pet_to_t1_tx, pet_t1_metric = _run_registration(fixed_t1, moving_pet, init_pet_t1)
    pet_in_t1 = sitk.Resample(moving_pet, fixed_t1, pet_to_t1_tx, sitk.sitkLinear, 0.0)

    out_path = pet_path.with_name(pet_path.name.replace(".nii.gz", "_in_t1.nii.gz"))
    sitk.WriteImage(pet_in_t1, str(out_path))

    confidence = max(0.0, min(1.0, abs(pet_t1_metric)))
    return out_path, confidence
