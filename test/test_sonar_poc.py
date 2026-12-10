"""Functional and regression tests for the stereo-to-sonar pipeline."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ape.sonar_poc import demo, disparity, iou, main, project


class DisparityTests(unittest.TestCase):
    def test_known_horizontal_shift(self):
        rng = np.random.default_rng(42)
        texture = rng.integers(0, 256, (32, 86), dtype=np.uint8)
        left = texture[:, :80]
        right = texture[:, 6:]
        result = disparity(left, right, max_disparity=12)
        np.testing.assert_array_equal(result[3:-3, 15:-3], 6)

    def test_constant_intensity_is_ambiguous(self):
        image = np.full((32, 64), 100, dtype=np.uint8)
        result = disparity(image, image, max_disparity=12)
        self.assertTrue(np.isnan(result).all())

    def test_incompatible_image_sizes_are_rejected(self):
        left = np.zeros((32, 64), dtype=np.uint8)
        with self.assertRaises(ValueError):
            disparity(left, left[:, :-1], max_disparity=12)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        _, _, _, self.calibration, _, _ = demo()
        self.calibration.update(cx=20, cy=10)
        self.disparities = np.full((21, 41), 18.0)
        self.selected = np.zeros(self.disparities.shape, dtype=bool)

    def test_on_axis_detection_projects_to_expected_sonar_bin(self):
        self.selected[10, 20] = True
        result = project(self.disparities, self.selected, self.calibration)
        # The extrinsic maps (0, 0, 2) m to (0.12, 0, 2.08) m.
        np.testing.assert_array_equal(np.argwhere(result), [[54, 138]])

    def test_point_outside_elevation_aperture_is_rejected(self):
        self.selected[20, 20] = True
        self.calibration["elevation_deg"] = [-1, 1]
        self.assertFalse(project(self.disparities, self.selected, self.calibration).any())

    def test_point_beyond_maximum_range_is_rejected(self):
        self.selected[10, 20] = True
        self.calibration["range_m"] = [0.5, 2]
        self.assertFalse(project(self.disparities, self.selected, self.calibration).any())

    def test_empty_detection_produces_empty_sonar_mask(self):
        result = project(self.disparities, self.selected, self.calibration)
        self.assertEqual(result.shape, (256, 256))
        self.assertFalse(result.any())


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        stdout, stderr = StringIO(), StringIO()
        argv = ["ape.sonar_poc", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                main()
            except SystemExit as error:
                return error.code, stderr.getvalue()
        return 0, stdout.getvalue()

    def test_synthetic_demo_and_file_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory) / "generated"
            replayed = Path(directory) / "replayed"
            exit_code, stdout = self.run_cli("--out", generated)
            self.assertEqual(exit_code, 0)
            self.assertIn("Synthetic IoU", stdout)

            output_files = {
                "left.png", "right.png", "sonar.png", "calibration.json",
                "disparity_px.npy", "disparity.png", "disparity_reference.png",
                "stereo_mask.png", "sonar_mask.png", "sonar_overlay.png",
                "sonar_reference.png",
            }
            self.assertEqual({path.name for path in generated.iterdir()}, output_files)
            exit_code, stderr = self.run_cli(
                "--out", replayed,
                "--left", generated / "left.png",
                "--right", generated / "right.png",
                "--sonar", generated / "sonar.png",
                "--calibration", generated / "calibration.json",
            )
            self.assertEqual(exit_code, 0, stderr)
            for name in ("disparity_px.npy", "stereo_mask.png", "sonar_mask.png",
                         "sonar_overlay.png"):
                with self.subTest(file=name):
                    self.assertEqual((generated / name).read_bytes(),
                                     (replayed / name).read_bytes())

            _, _, _, _, stereo_reference, _ = demo()
            stereo_mask = self.read_image(generated / "stereo_mask.png")
            sonar_mask = self.read_image(generated / "sonar_mask.png")
            sonar_reference = self.read_image(generated / "sonar_reference.png")
            calibration = json.loads((generated / "calibration.json").read_text())
            self.assertEqual(sonar_mask.shape, tuple(calibration["sonar_shape"]))
            self.assertLessEqual(set(np.unique(sonar_mask)), {0, 255})

            # Baseline IoUs are 0.105 and 0.070 for the uniform square.
            # Allow small numerical differences while catching lost detections.
            self.assertGreaterEqual(iou(stereo_mask != 0, stereo_reference), 0.10)
            self.assertGreaterEqual(iou(sonar_mask != 0, sonar_reference != 0), 0.065)

            overlay = self.read_image(generated / "sonar_overlay.png")
            sonar = self.read_image(generated / "sonar.png")
            expected_overlay = np.repeat(sonar[:, :, None], 3, axis=2)
            expected_overlay[sonar_mask != 0] = [255, 85, 55]
            np.testing.assert_array_equal(overlay, expected_overlay)

    def test_partial_input_triplet_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            exit_code, stderr = self.run_cli("--out", out, "--left", "left.png")
            self.assertEqual(exit_code, 2)
            self.assertIn("Provide all four input files", stderr)
            self.assertFalse(out.exists())

    @staticmethod
    def read_image(path):
        with Image.open(path) as image:
            return np.array(image)


if __name__ == "__main__":
    unittest.main()
