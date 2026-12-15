"""Hermetic unit tests for dti-inference. No Postgres or Docker."""

from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np
import SimpleITK as sitk

from tractseg_runner import run_tractseg_segmentation
from roi_extraction import cingulum_mean_fa_with_mask, RoiExtractionError


class DtiInferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path("./tmp_test_dir")
        self.tmp_dir.mkdir(exist_ok=True)

        self.mock_fa_path = self.tmp_dir / "mock_fa.nii.gz"
        self.mock_b0_path = self.tmp_dir / "mock_b0.nii.gz"
        self.mock_mni_path = self.tmp_dir / "mock_mni.nii.gz"

        fa_arr = np.zeros((64, 64, 64), dtype=np.float32)
        fa_arr[20:40, 20:40, 20:40] = 0.55  # cingulum tract
        fa_arr[5:15, 20:30, 20:30] = 0.15   # grey matter / low FA

        fa_img = sitk.GetImageFromArray(fa_arr)
        fa_img.SetSpacing([1.0, 1.0, 1.0])
        fa_img.SetOrigin([0.0, 0.0, 0.0])
        sitk.WriteImage(fa_img, str(self.mock_fa_path))
        
        b0_arr = np.zeros((64, 64, 64), dtype=np.float32)
        b0_arr[20:40, 20:40, 20:40] = 100.0
        b0_arr[5:15, 20:30, 20:30] = 50.0

        b0_img = sitk.GetImageFromArray(b0_arr)
        b0_img.SetSpacing([1.0, 1.0, 1.0])
        b0_img.SetOrigin([0.0, 0.0, 0.0])
        sitk.WriteImage(b0_img, str(self.mock_b0_path))

        # mock MNI; same grid as FA
        mni_arr = np.zeros((64, 64, 64), dtype=np.float32)
        mni_arr[20:40, 20:40, 20:40] = 100.0
        mni_arr[5:15, 20:30, 20:30] = 50.0
        
        mni_img = sitk.GetImageFromArray(mni_arr)
        mni_img.SetSpacing([1.0, 1.0, 1.0])
        mni_img.SetOrigin([0.0, 0.0, 0.0])
        sitk.WriteImage(mni_img, str(self.mock_mni_path))

    def tearDown(self):
        if self.mock_fa_path.exists():
            self.mock_fa_path.unlink()
        if self.mock_b0_path.exists():
            self.mock_b0_path.unlink()
        if self.mock_mni_path.exists():
            self.mock_mni_path.unlink()
        if self.tmp_dir.exists():
            self.tmp_dir.rmdir()

    def test_run_tractseg_segmentation_fallback(self):
        res = run_tractseg_segmentation(self.mock_fa_path, self.mock_b0_path, self.mock_mni_path)
        self.assertEqual(res["mode"], "fallback-atlas")
        self.assertIn("cingulum_mask", res)
        self.assertIsInstance(res["cingulum_mask"], np.ndarray)
        self.assertTrue(0.0 <= res["confidence"] <= 1.0)

    def test_cingulum_mean_fa_with_mask(self):
        cingulum_mask = np.zeros((64, 64, 64), dtype=bool)
        cingulum_mask[20:40, 20:40, 20:40] = True

        res = cingulum_mean_fa_with_mask(
            self.mock_fa_path,
            cingulum_mask
        )
        self.assertAlmostEqual(res["fa_cingulum"], 0.55, places=4)
        self.assertAlmostEqual(res["cingulum_roi_voxel_count"], float(cingulum_mask.sum()), places=4)

    def test_cingulum_mean_fa_empty_mask_raises(self):
        cingulum_mask = np.zeros((64, 64, 64), dtype=bool)
        
        with self.assertRaises(RoiExtractionError):
            cingulum_mean_fa_with_mask(self.mock_fa_path, cingulum_mask)


if __name__ == "__main__":
    unittest.main()
