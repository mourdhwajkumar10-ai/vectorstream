"""Unit tests for URL normalization, source collection, config, and image encoding."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vectorstream.config import Settings
from vectorstream.imaging import (
    collect_image_sources,
    normalize_image_url,
    parse_image_urls,
    url_to_label,
)

HAS_PIL = importlib.util.find_spec("PIL") is not None


class ImagingAndConfigTests(unittest.TestCase):
    def test_normalize_image_url_transforms_share_links(self) -> None:
        self.assertEqual(
            normalize_image_url("https://github.com/org/repo/blob/main/img/plan.png)"),
            "https://raw.githubusercontent.com/org/repo/main/img/plan.png",
        )
        self.assertEqual(
            normalize_image_url("https://drive.google.com/file/d/abc123_XYZ/view?usp=sharing"),
            "https://drive.google.com/uc?export=download&id=abc123_XYZ",
        )
        self.assertEqual(
            normalize_image_url("https://drive.google.com/open?id=xyz_789"),
            "https://drive.google.com/uc?export=download&id=xyz_789",
        )
        self.assertEqual(
            normalize_image_url("https://www.dropbox.com/s/123/test.png?dl=0"),
            "https://www.dropbox.com/s/123/test.png?dl=1",
        )

    def test_parse_image_urls_skips_comments_and_splits_multiple(self) -> None:
        raw = """
        # Comment line should be ignored
        https://example.com/a.png, https://example.com/b.jpg
        ftp://example.com/ignored.png

        https://example.com/c.webp
        """
        urls = parse_image_urls(raw)
        self.assertEqual(
            urls,
            [
                "https://example.com/a.png",
                "https://example.com/b.jpg",
                "https://example.com/c.webp",
            ],
        )

    def test_url_to_label_handles_missing_extension(self) -> None:
        self.assertEqual(url_to_label("https://cdn.example.com/path/floorplan.png", 1), "floorplan.png")
        self.assertEqual(url_to_label("https://images.example.com/view?id=42", 3), "images.example.com_3.png")

    def test_collect_image_sources_deduplicates_urls_and_files(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            sources = collect_image_sources(
                urls_text="https://example.com/a.png\nhttps://example.com/a.png",
                multi_files=[tmp.name, "/nonexistent/file.png"],
                single_image=tmp.name,
            )
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0].kind, "url")
        self.assertEqual(sources[1].kind, "file")
        self.assertEqual(sources[1].label, Path(tmp.name).name)

    def test_settings_from_env_overrides(self) -> None:
        env = {
            "VECTORSTREAM_VLLM_URL": "http://localhost:9000/v1",
            "VECTORSTREAM_MODEL": "Custom-SVG",
            "VECTORSTREAM_MAX_CONCURRENCY": "16",
            "VECTORSTREAM_SHARE": "true",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = Settings.from_env()
        self.assertEqual(cfg.vllm_base_url, "http://localhost:9000/v1")
        self.assertEqual(cfg.model_name, "Custom-SVG")
        self.assertEqual(cfg.max_concurrency, 16)
        self.assertTrue(cfg.share)

    @unittest.skipUnless(HAS_PIL, "Pillow is not installed in this environment")
    def test_encode_pil_2048_pads_and_flattens_alpha(self) -> None:
        from PIL import Image

        from vectorstream.imaging import encode_pil_2048, flatten_alpha

        rgba = Image.new("RGBA", (64, 32), (255, 0, 0, 0))
        rgb = flatten_alpha(rgba)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))

        data_url = encode_pil_2048(rgba)
        self.assertTrue(data_url.startswith("data:image/png;base64,"))


if __name__ == "__main__":
    unittest.main()
