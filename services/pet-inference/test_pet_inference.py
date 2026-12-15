"""Hermetic unit tests for pet-inference. No Postgres or Docker."""

from __future__ import annotations

import unittest
from unittest import mock
from pathlib import Path
import numpy as np
import SimpleITK as sitk

from fastsurfer_runner import run_fastsurfer_segmentation
from registration import register_pet_to_t1
from suvr import compute_suvr_with_masks, SuvrError


class PetInferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path("./tmp_test_dir")
        self.tmp_dir.mkdir(exist_ok=True)

        self.mock_t1_path = self.tmp_dir / "mock_t1.nii.gz"
        self.mock_pet_path = self.tmp_dir / "mock_pet.nii.gz"
        self.mock_mni_path = self.tmp_dir / "mock_mni.nii.gz"

        t1_arr = np.zeros((64, 64, 64), dtype=np.float32)
        t1_arr[20:40, 20:40, 20:40] = 100.0
        t1_arr[5:15, 20:30, 20:30] = 50.0
        
        t1_img = sitk.GetImageFromArray(t1_arr)
        t1_img.SetSpacing([1.0, 1.0, 1.0])
        t1_img.SetOrigin([0.0, 0.0, 0.0])
        sitk.WriteImage(t1_img, str(self.mock_t1_path))
        
        pet_arr = np.zeros((64, 64, 64), dtype=np.float32)
        pet_arr[20:40, 20:40, 20:40] = 2.5  # Cortical target
        pet_arr[5:15, 20:30, 20:30] = 1.0  # Cerebellum reference
        
        pet_img = sitk.GetImageFromArray(pet_arr)
        pet_img.SetSpacing([1.0, 1.0, 1.0])
        pet_img.SetOrigin([0.0, 0.0, 0.0])
        sitk.WriteImage(pet_img, str(self.mock_pet_path))
        
        # mock MNI; same grid as T1
        mni_arr = np.zeros((64, 64, 64), dtype=np.float32)
        mni_arr[20:40, 20:40, 20:40] = 100.0
        mni_arr[5:15, 20:30, 20:30] = 50.0
        
        mni_img = sitk.GetImageFromArray(mni_arr)
        mni_img.SetSpacing([1.0, 1.0, 1.0])
        mni_img.SetOrigin([0.0, 0.0, 0.0])
        sitk.WriteImage(mni_img, str(self.mock_mni_path))


    def tearDown(self):
        if self.mock_t1_path.exists():
            self.mock_t1_path.unlink()
        if self.mock_pet_path.exists():
            self.mock_pet_path.unlink()
        if self.mock_mni_path.exists():
            self.mock_mni_path.unlink()
        if self.tmp_dir.exists():
            self.tmp_dir.rmdir()

    def test_run_fastsurfer_segmentation_fallback(self):
        with mock.patch("fastsurfer_runner._ATLAS_NII", self.mock_mni_path):
            res = run_fastsurfer_segmentation(self.mock_t1_path, self.mock_mni_path)
            self.assertEqual(res["mode"], "fallback-atlas")
            self.assertIn("cortical_mask", res)
            self.assertIn("cerebellum_mask", res)
            self.assertIsInstance(res["cortical_mask"], np.ndarray)
            self.assertIsInstance(res["cerebellum_mask"], np.ndarray)
            self.assertTrue(0.0 <= res["confidence"] <= 1.0)

    def test_register_pet_to_t1(self):
        out_path, confidence = register_pet_to_t1(self.mock_pet_path, self.mock_t1_path)
        self.assertTrue(out_path.exists())
        self.assertTrue(0.0 <= confidence <= 1.0)
        out_path.unlink()

    def test_compute_suvr_with_masks(self):
        cortical_mask = np.zeros((64, 64, 64), dtype=bool)
        cortical_mask[20:40, 20:40, 20:40] = True
        
        cerebellum_mask = np.zeros((64, 64, 64), dtype=bool)
        cerebellum_mask[5:15, 20:30, 20:30] = True


        res = compute_suvr_with_masks(
            self.mock_pet_path,
            cortical_mask,
            cerebellum_mask
        )
        self.assertAlmostEqual(res["suvr"], 2.5 / 1.0, places=4)
        self.assertAlmostEqual(res["reference_region_mean_uptake"], 1.0, places=4)
        self.assertAlmostEqual(res["cortical_target_mean_uptake"], 2.5, places=4)

    def test_compute_suvr_empty_mask_raises(self):
        cortical_mask = np.zeros((10, 10, 10), dtype=bool)
        cerebellum_mask = np.zeros((10, 10, 10), dtype=bool)
        
        with self.assertRaises(SuvrError):
            compute_suvr_with_masks(self.mock_pet_path, cortical_mask, cerebellum_mask)


if __name__ == "__main__":
    unittest.main()
