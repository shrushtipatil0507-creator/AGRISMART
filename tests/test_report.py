import unittest
from datetime import datetime

from PIL import Image

from src.advisory_rules import fertilizer_advisory, irrigation_advisory
from src.report import build_report_pdf
from src.weather_service import build_weather_risks

WEATHER = {
    "current": {"temperature_2m": 19.4, "relative_humidity_2m": 88, "precipitation": 0.0},
    "daily": {
        "time": ["2026-12-20", "2026-12-21"],
        "temperature_2m_min": [16.1, 16.8],
        "temperature_2m_max": [29.5, 30.2],
        "precipitation_sum": [12.4, 9.8],
        "precipitation_probability_max": [75, 60],
    },
}


class TestReport(unittest.TestCase):
    def test_empty_session_still_makes_a_pdf(self):
        pdf = build_report_pdf({}, generated_at=datetime(2026, 12, 20, 2, 0))
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_full_session_report(self):
        leaf = Image.new("RGB", (64, 64), (40, 140, 60))
        results = {
            "crop": {
                "inputs": {"N": 90, "P": 42, "K": 43, "temperature": 20.8,
                           "humidity": 82, "ph": 6.5, "rainfall": 202.9},
                "prediction": "rice",
                "top_k": [{"crop": "rice", "score": 0.935}, {"crop": "jute", "score": 0.065}],
            },
            "disease": {
                "predicted_class": "Tomato_healthy", "confidence": 0.998,
                "is_uncertain": False, "image": leaf, "heatmap": leaf,
            },
            "weather": {
                "place": {"name": "Kalaburagi", "admin1": "Karnataka", "country": "India"},
                "weather": WEATHER,
                "risks": build_weather_risks(WEATHER),
            },
            "fertilizer": fertilizer_advisory("Tomato", {
                "Nitrogen (N)": "Low", "Phosphorus (P)": "Medium", "Potassium (K)": "High",
            }),
            "irrigation": irrigation_advisory("Tomato", "Vegetative", "Dry", 22.2),
        }
        pdf = build_report_pdf(results)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 2000)

    def test_handles_characters_outside_latin1(self):
        advice = irrigation_advisory("Tomato — cherry ✓", "Vegetative", "Moist", 0)
        pdf = build_report_pdf({"irrigation": advice})
        self.assertTrue(pdf.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
