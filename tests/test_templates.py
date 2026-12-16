"""Unit tests for pure-stdlib studio HTML templates and code inspector formatting."""

from __future__ import annotations

import unittest

from vectorstream.ui.templates import (
    format_code_view,
    render_header_html,
    render_metrics_html,
    render_svg_gallery,
)


def _sample_slot(idx: int, filename: str = "plan.png", **overrides) -> dict:
    base = {
        "idx": idx,
        "filename": filename,
        "source_desc": filename,
        "status": "Valid SVG",
        "status_kind": "done",
        "raw_text": '<svg viewBox="0 0 10 10"><rect width="5" height="5"/></svg>',
        "live_svg": '<svg viewBox="0 0 10 10"><rect width="5" height="5"/></svg>',
        "clean_svg": '<svg viewBox="0 0 10 10"><rect width="5" height="5"/></svg>',
        "elem_count": 1,
        "layer": "walls",
        "in_tokens": 1200,
        "out_tokens": 350,
        "ttft": 0.42,
        "elapsed": 1.25,
        "decode_tps": 420.0,
        "overall_tps": 280.0,
        "is_done": True,
        "is_valid": True,
        "file_path": None,
        "error": None,
    }
    base.update(overrides)
    return base


class TemplateTests(unittest.TestCase):
    def test_render_header_and_metrics_escape_dynamic_text(self) -> None:
        header = render_header_html("<BadModel>", 16)
        self.assertIn("&lt;BadModel&gt;", header)
        self.assertIn("up to 16 streams", header)

        metrics = render_metrics_html(
            status="<Live>",
            status_kind="live",
            agg_tps=1500.25,
            avg_decode_tps=320.5,
            out_tokens=4200,
            in_tokens=1100,
            avg_ttft=0.35,
            elapsed=2.8,
            total_elems=120,
            done_count=1,
            batch_size=1,
            active_jobs=1,
            max_concurrency=32,
        )
        self.assertIn("&lt;Live&gt;", metrics)
        self.assertIn("1 SVG canvas", metrics)
        self.assertIn("0.35s", metrics)

    def test_render_svg_gallery_escapes_filenames_and_errors(self) -> None:
        empty_html = render_svg_gallery([], bg_mode="Dark")
        self.assertIn("vs-bg-dark", empty_html)

        single_html = render_svg_gallery(
            [
                _sample_slot(
                    0,
                    filename="<img src=x onerror=alert(1)>.png",
                    live_svg=None,
                    error="<boom>",
                    status_kind="err",
                    status="Error",
                )
            ],
            bg_mode="Checkerboard",
        )
        self.assertIn("vs-grid-single", single_html)
        self.assertIn("vs-bg-checker", single_html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;.png", single_html)
        self.assertIn("&lt;boom&gt;", single_html)

    def test_gallery_counts_slots_by_state(self) -> None:
        states = (("live", "Drawing Live"), ("idle", "Queued"), ("err", "Error"), ("done", "Valid SVG"))
        slots = [
            _sample_slot(i, status_kind=kind, status=status)
            for i, (kind, status) in enumerate((*states, ("warn", "Repaired SVG"), ("warn", "Stopped")))
        ]
        page = render_svg_gallery(slots)
        for group, count in (("drawing", 1), ("queued", 1), ("failed", 2), ("done", 2)):
            self.assertEqual(page.count(f'data-group="{group}"'), count)
            self.assertIn(f"{group.capitalize()} <b>{count}</b>", page)

    def test_format_code_view_selection_and_streaming_truncation(self) -> None:
        slots = [
            _sample_slot(i, filename=f"img_{i}.png", clean_svg=None, raw_text="x" * 4000)
            for i in range(4)
        ]
        selected = format_code_view(slots, selected="#2 · img_1.png", streaming=True)
        self.assertEqual(selected, "x" * 4000)

        combined = format_code_view(slots, selected="All SVGs (combined)", streaming=True)
        self.assertIn("live streaming (select individual image", combined)


if __name__ == "__main__":
    unittest.main()
