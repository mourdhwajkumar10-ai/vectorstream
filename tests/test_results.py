"""Published numbers must be computed correctly and say how they were measured."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vectorstream.results import headline_rows, plot_sweep, summarize_session, write_report


def request(end: float, elapsed: float, tokens: int = 100, **changes) -> dict:
    return {
        "started_at": end - elapsed, "finished_at": end, "outcome": "completed", "valid_svg": True, "queue_sec": 0.0,
        "prep_sec": 0.5, "ttft_sec": 1.0, "elapsed_sec": elapsed, "input_tokens": 7,
        "output_tokens": tokens, **changes,
    }  # fmt: skip


def level(cache: str, concurrency: int, speed: float) -> dict:
    spread = {"p50": 0.1, "p90": 0.2, "p95": 0.3, "p99": 0.4}
    return {
        "cache": cache, "concurrency": concurrency, "requests": 100, "errors": 0,
        "output_tokens_per_sec": speed, "ttft_sec": spread, "tpot_ms": spread, "e2e_sec": spread,
    }  # fmt: skip


SWEEP = {
    "measured_at": "2026-01-01T00:00:00+00:00",
    "max_tokens": 2000,
    "levels": [level("cold", 1, 400), level("cold", 8, 2000), level("warm", 1, 450), level("warm", 8, 9000)],
}


class ResultsTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def summarize(self, *records: dict) -> dict:
        path = self.dir / "requests.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return summarize_session(path)

    def test_idle_time_is_not_counted_and_overlap_is_counted_once(self) -> None:
        # Two overlapping requests cover 0-10 and 5-15, then nothing until 100-105.
        summary = self.summarize(request(10, 10), request(15, 10), request(105, 5))
        self.assertEqual(summary["output_tokens_per_sec"], 300 / 20)
        self.assertEqual(summary["peak_parallel"], 2)
        self.assertEqual(summary["images_per_min"], 9)

    def test_failures_are_counted_but_do_not_skew_latency(self) -> None:
        summary = self.summarize(
            request(10, 2, queue_sec=3.0),
            request(11, 500, outcome="failed", ttft_sec=None),
            request(12, 500, outcome="stopped", ttft_sec=None),
        )
        self.assertEqual([summary[k] for k in ("completed", "failed", "stopped")], [1, 1, 1])
        self.assertEqual(summary["visitor_first_token_sec"]["p99"], 4.0)
        self.assertEqual(summary["visitor_total_sec"]["p99"], 5.0)
        self.assertEqual(summary["server_ttft_sec"]["p99"], 0.5)
        self.assertEqual(summary["queue_sec"]["p90"], 3.0)
        self.assertEqual(summary["stream_tokens_per_sec"]["p50"], 100)

    def test_no_traffic_yet(self) -> None:
        self.assertEqual(
            summarize_session(self.dir / "missing"), {"completed": 0, "failed": 0, "stopped": 0}
        )

    def test_headline_uses_cold_results_and_states_conditions(self) -> None:
        rows = headline_rows(sweep=SWEEP)
        self.assertEqual(rows[0][:2], ("Peak throughput", "2,000 tokens/s"))
        self.assertIn("cold cache, 8 at once, 100 requests (0 failed)", rows[0][2])
        self.assertIn("5.0x", [value for _, value, _ in rows])

    def test_report_works_at_every_stage_and_escapes_filenames(self) -> None:
        drawing = {
            "image": "in/<b>.png", "valid_svg": True, "edge_f1": 0.9, "ssim": 0.8,
            "blank_ssim": 0.7, "output_tokens": 900, "elapsed_sec": 3.0,
        }  # fmt: skip
        quality = {
            "runs": [{**drawing, "valid_rate": 1.0, "max_tokens": 30000, "requests": [drawing]}]
        }
        chart = self.dir / "chart.png"
        Image.new("RGB", (4, 4)).save(chart)
        session = self.summarize(request(10, 2))
        path = self.dir / "report.html"
        for stage in ({}, {"session": session}, {"session": session, "sweep": SWEEP, "chart": chart}):
            write_report(path, "A100", **stage)
        write_report(path, "A100", session, SWEEP, quality, chart)
        page = path.read_text(encoding="utf-8")
        self.assertIn("&lt;b&gt;.png", page)
        self.assertNotIn("<b>", page)
        self.assertIn("data:image/png;base64,", page)
        self.assertIn("9,000", page)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def test_chart_is_saved_even_if_the_warm_half_is_missing(self) -> None:
        partial = {**SWEEP, "levels": SWEEP["levels"][:2]}
        for sweep in (SWEEP, partial):
            plot_sweep(sweep, "A100", self.dir / "chart.png")
            with Image.open(self.dir / "chart.png") as image:
                self.assertGreater(image.width, 1000)


if __name__ == "__main__":
    unittest.main()
