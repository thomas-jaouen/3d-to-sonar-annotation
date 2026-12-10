"""Tests for the KITTI disparity-to-sonar pipeline."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from ape.disparity_to_sonar import ground_plane, render_fan


ROOT = Path(__file__).resolve().parents[1]
KITTI = ROOT / "data/kitti_stereo_2012/training"
DISPARITY = KITTI / "disp_noc/000006_10.png"
CALIBRATION = KITTI / "calib/000006.txt"


class KittiSonarTests(unittest.TestCase):
    def test_ground_plane_with_obstacles(self):
        x, z = np.meshgrid(np.linspace(-3, 3, 18), np.linspace(5, 30, 24))
        ground = np.column_stack((x.ravel(), np.full(x.size, 1.6), z.ravel()))
        obstacles = ground[::4].copy()
        obstacles[:, 1] -= 0.75
        normal, offset = ground_plane(np.vstack((ground, obstacles)))
        np.testing.assert_allclose(normal, [0, -1, 0], atol=1e-8)
        self.assertAlmostEqual(offset, 1.6)
        np.testing.assert_allclose(obstacles @ normal + offset, 0.75)

    def test_too_few_ground_points_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Too few valid road points"):
            ground_plane(np.zeros((10, 3)))

    def test_fan_has_blue_background_yellow_return_and_red_origin(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[1, 2] = True
        fan = np.asarray(render_fan(mask, {"range_m": [1, 50],
                                          "azimuth_deg": [-40, 40]}))
        self.assertEqual(fan.shape, (650, 825, 3))
        np.testing.assert_array_equal(fan[640, 412], [255, 40, 40])
        np.testing.assert_array_equal(fan[0, 0], [0, 0, 0])
        self.assertTrue(np.any(np.all(fan == [22, 49, 121], axis=-1)))
        self.assertTrue(np.any(np.all(fan == [255, 225, 55], axis=-1)))

    @unittest.skipUnless(DISPARITY.is_file() and CALIBRATION.is_file(),
                         "KITTI scene 000006 disparity and calibration are unavailable")
    def test_kitti_scene_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            result = subprocess.run(
                [sys.executable, "-m", "ape.disparity_to_sonar",
                 "--disparity", str(DISPARITY), "--calibration", str(CALIBRATION),
                 "--out", directory],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({path.name for path in out.iterdir()},
                             {"above_ground.png", "sonar_mask_polar.png", "sonar_fan.png"})
            with Image.open(DISPARITY) as image:
                disparity = np.array(image)
            with Image.open(out / "above_ground.png") as image:
                selected = np.array(image)
            self.assertEqual(selected.shape, disparity.shape)
            self.assertEqual(set(np.unique(selected)), {0, 255})
            self.assertFalse(np.any(selected[disparity == 0]))
            # The reference run selects about 72,800 pixels and 6,200 bins.
            self.assertGreater(np.count_nonzero(selected), 65_000)
            self.assertLess(np.count_nonzero(selected), 80_000)
            with Image.open(out / "sonar_mask_polar.png") as image:
                polar = np.array(image)
            self.assertEqual(polar.shape, (400, 512))
            self.assertEqual(set(np.unique(polar)), {0, 255})
            self.assertGreater(np.count_nonzero(polar), 5_500)
            self.assertLess(np.count_nonzero(polar), 7_000)
            with Image.open(out / "sonar_fan.png") as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((412, 640)), (255, 40, 40))
