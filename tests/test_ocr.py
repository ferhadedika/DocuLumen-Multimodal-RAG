import unittest

from PIL import Image

from app.ocr import OCRLine, select_relevant_crop


class RelevantCropTests(unittest.TestCase):
    def test_crop_includes_query_row_and_neighboring_values(self) -> None:
        image = Image.new("RGB", (1700, 2200), "white")
        lines = (
            OCRLine("Plexus Corp", (50, 100, 300, 125)),
            OCRLine("September 28", (900, 825, 1100, 852)),
            OCRLine("2019", (970, 850, 1025, 879)),
            OCRLine("Other segment 90,600", (1000, 710, 1250, 735)),
            OCRLine("Total assets", (50, 900, 250, 925)),
            OCRLine("2,000,883", (1400, 1060, 1600, 1085)),
            OCRLine("Total liabilities", (50, 1100, 280, 1125)),
        )

        crop, text = select_relevant_crop(
            image,
            lines,
            "What were Plexus Corp total assets as of September 28, 2019?",
        )

        self.assertIsNotNone(crop)
        self.assertEqual(crop.width, image.width)
        self.assertLess(crop.height, image.height)
        self.assertIn("2,000,883", text)
        self.assertIn("Total liabilities", text)
        self.assertNotIn("Plexus Corp", text)
        self.assertNotIn("90,600", text)

    def test_falls_back_to_full_ocr_text_when_no_query_term_matches(self) -> None:
        image = Image.new("RGB", (800, 1000), "white")
        lines = (OCRLine("Revenue 2019", (20, 20, 150, 45)),)

        crop, text = select_relevant_crop(image, lines, "employee benefits")

        self.assertIsNone(crop)
        self.assertEqual(text, "Revenue 2019")


if __name__ == "__main__":
    unittest.main()
