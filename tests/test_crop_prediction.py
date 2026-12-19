
import unittest

from src.predict_crop import predict_crop, predict_crop_top_k


class TestCropPrediction(unittest.TestCase):

    def test_crop_prediction_returns_result(self):
        sample_values = [90, 42, 43, 20.8, 82, 6.5, 202.9]
        result = predict_crop(sample_values)

        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_crop_prediction_is_valid(self):
        sample_values = [90, 42, 43, 20.8, 82, 6.5, 202.9]
        result = predict_crop(sample_values)

        self.assertEqual(result, "rice")

    def test_rejects_wrong_number_of_values(self):
        with self.assertRaises(ValueError):
            predict_crop([90, 42, 43])

    def test_rejects_non_numeric_values(self):
        with self.assertRaises(ValueError):
            predict_crop([90, 42, "invalid", 20.8, 82, 6.5, 202.9])

    def test_rejects_infinite_values(self):
        with self.assertRaises(ValueError):
            predict_crop([90, 42, 43, float("inf"), 82, 6.5, 202.9])

    def test_top_k_returns_three_ranked_crops(self):
        sample_values = [90, 42, 43, 20.8, 82, 6.5, 202.9]
        top = predict_crop_top_k(sample_values, k=3)

        self.assertEqual(len(top), 3)
        scores = [item["score"] for item in top]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))
        self.assertLessEqual(sum(scores), 1.0 + 1e-9)

    def test_top_k_first_choice_matches_prediction(self):
        sample_values = [90, 42, 43, 20.8, 82, 6.5, 202.9]
        self.assertEqual(predict_crop_top_k(sample_values)[0]["crop"], predict_crop(sample_values))

    def test_top_k_rejects_invalid_k(self):
        with self.assertRaises(ValueError):
            predict_crop_top_k([90, 42, 43, 20.8, 82, 6.5, 202.9], k=0)


if __name__ == "__main__":
    unittest.main()
