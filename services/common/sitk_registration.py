"""Shared SimpleITK Mattes-MI registration recipe.

Mattes MI is a heuristic confidence, not a validated accuracy score.
Metric sampling uses a fixed seed -- the wall-clock default made results
drift between runs.
"""

from __future__ import annotations

import SimpleITK as sitk


def configure_mattes_registration(number_of_iterations: int) -> sitk.ImageRegistrationMethod:
    """Build the shared Mattes-MI registration method (pre-initial-transform).

    The caller sets the initial transform and executes.
    """
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, seed=1729)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-4, numberOfIterations=number_of_iterations
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    return reg
