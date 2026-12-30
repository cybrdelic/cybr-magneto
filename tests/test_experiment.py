"""CPU-only checks. GPU acceptance is a separate, explicit command."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from magneto.solver import FRAMES, SHAPE, STEPS, inputs, top_map, verify, volume


class TestExperiment(unittest.TestCase):
    def test_pair(self):
        streams = inputs("carrier", FRAMES)
        lower = streams["lower.bin"]
        self.assertEqual(lower.shape, (FRAMES * STEPS, 12))
        a, b = np.split(lower, 2, axis=1)
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        np.testing.assert_array_equal(a[:, 4:], -b[:, 4:])
        np.testing.assert_allclose(
            np.linalg.norm(a[:, 4:] - b[:, 4:], axis=1), 28, atol=3e-6
        )
        self.assertGreater(a[:, 3].min(), 14)
        self.assertTrue((streams["path.bin"][:, [6, 10]] == 0).all())

    def test_tilt(self):
        lower = inputs("precession", FRAMES)["lower.bin"]
        self.assertEqual(lower.shape, (FRAMES * STEPS, 7))
        np.testing.assert_allclose(np.linalg.norm(lower[:, 4:], axis=1), 1, atol=1e-6)
        self.assertAlmostEqual(
            float(lower[:, 5].min()), np.cos(np.deg2rad(12)), places=6
        )

    def test_seed(self):
        a = inputs("carrier", 1)["seed.bin"]
        b = inputs("precession", 3)["seed.bin"]
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(float(a.std()), 0.016, places=6)

    def test_level_surface(self):
        sdf = np.broadcast_to(
            ((np.arange(SHAPE[0]) - 20.5) * 1024)[:, None, None], SHAPE
        )
        np.testing.assert_allclose(top_map(sdf), 0)
        with self.assertRaises(ValueError):
            top_map(np.zeros(SHAPE, dtype=np.int16))

    def test_truncated_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "fluid.bin").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                volume(d)
            with self.assertRaises(ValueError):
                verify("carrier", d)

    def test_bad_duration(self):
        for n in (0, -1, FRAMES + 1):
            with self.assertRaises(ValueError):
                inputs("carrier", n)
