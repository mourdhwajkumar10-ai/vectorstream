"""Unit tests for the vLLM DeepSeek-OCR 2048x2048 processor patcher."""

from __future__ import annotations

import unittest

from patch_vllm_2048 import patch_deepseek_ocr_source


class PatchVllm2048Tests(unittest.TestCase):
    def test_patches_all_three_settings_and_is_idempotent(self) -> None:
        sample = (
            "BASE_SIZE = 1024\n"
            "IMAGE_SIZE: int = 640\n"
            "CROP_MODE = True\n"
            "OTHER = 'keep'\n"
        )
        patched, count = patch_deepseek_ocr_source(sample)
        self.assertEqual(count, 3)
        self.assertIn("BASE_SIZE = 2048", patched)
        self.assertIn("IMAGE_SIZE: int = 2048", patched)
        self.assertIn("CROP_MODE = False", patched)
        self.assertIn("OTHER = 'keep'", patched)

        patched_again, count_again = patch_deepseek_ocr_source(patched)
        self.assertEqual(count_again, 0)
        self.assertEqual(patched_again, patched)

    def test_raises_when_expected_symbol_is_missing(self) -> None:
        incomplete = "BASE_SIZE = 1024\nIMAGE_SIZE = 640\n"
        with self.assertRaises(RuntimeError):
            patch_deepseek_ocr_source(incomplete)


if __name__ == "__main__":
    unittest.main()
