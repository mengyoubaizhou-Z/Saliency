import unittest

import numpy as np
import torch

from data import content_box
from model import native_map, training_scores
from spatial_metrics import emd_score, ssim_score
from transalnet import INPUT_SIZE


class SaliencyTests(unittest.TestCase):
    def test_spatial_transport_uses_distance_and_diagonal_units(self):
        target = np.zeros((18, 32), dtype=np.uint8)
        prediction = np.zeros_like(target)
        target[2, 3], prediction[6, 6] = 255, 255
        self.assertEqual(emd_score(target, target), 0.0)
        self.assertAlmostEqual(emd_score(target, prediction), 5 / np.hypot(32, 18))

    def test_ssim_for_equivalent_8_and_16_bit_maps(self):
        target = np.arange(256, dtype=np.uint8).reshape(16, 16)
        prediction = target.astype(np.uint16) * 257
        self.assertAlmostEqual(ssim_score(target, prediction), 1.0, places=6)
        self.assertLess(ssim_score(target, np.flipud(prediction)), 1.0)

    def test_padding_is_excluded_from_loss_and_native_export(self):
        original = (160, 90)
        left, top, right, bottom = content_box(original, INPUT_SIZE)
        self.assertEqual((left, top, right, bottom), (0, 36, 384, 252))
        density = np.ones(INPUT_SIZE, dtype=np.float32)
        density[top:bottom] = 0.1
        self.assertTrue((native_map(density, original) == 65535).all())
        logits = torch.tensor([[[[20., 1., 2., 30.]]]])
        target = torch.tensor([[[[0., 1., 2., 0.]]]])
        valid = torch.tensor([[[[False, True, True, False]]]])
        masked = training_scores(logits, target, valid)
        cropped = training_scores(logits[..., 1:3], target[..., 1:3])
        for actual, expected in zip(masked, cropped):
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
