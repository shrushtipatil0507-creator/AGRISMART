import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.gradcam import compute_gradcam, overlay_heatmap
from src.predict_disease import load_class_names, predict_disease

SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "sample_leaf.jpg"


class TestGradCam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = Image.open(SAMPLE_IMAGE).convert("RGB")
        cls.heatmap, cls.class_index = compute_gradcam(cls.image)

    def test_heatmap_is_normalised_grid(self):
        self.assertEqual(self.heatmap.ndim, 2)
        self.assertGreaterEqual(float(self.heatmap.min()), 0.0)
        self.assertAlmostEqual(float(self.heatmap.max()), 1.0, places=5)

    def test_explains_the_predicted_class(self):
        prediction = predict_disease(self.image)
        self.assertEqual(load_class_names()[self.class_index], prediction["predicted_class"])

    def test_overlay_keeps_image_size(self):
        overlay = overlay_heatmap(self.image, self.heatmap)
        self.assertEqual(overlay.size, self.image.size)
        self.assertEqual(overlay.mode, "RGB")

    def test_overlay_accepts_blank_heatmap(self):
        overlay = overlay_heatmap(self.image, np.zeros((7, 7)))
        self.assertEqual(overlay.size, self.image.size)


if __name__ == "__main__":
    unittest.main()
