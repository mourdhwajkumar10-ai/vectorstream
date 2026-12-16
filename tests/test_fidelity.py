"""Fidelity scores must rank good reconstructions above bad ones."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from vectorstream.fidelity import (
    compare,
    content_box,
    edge_f1,
    evaluate_reports,
    find_browser,
    pareto_front,
    render_svg,
    ssim,
)

try:
    BROWSER = find_browser()
except RuntimeError:
    BROWSER = ""

PLAN_SVG = (
    '<svg viewBox="0 0 1024 1024"><rect width="1024" height="1024" fill="white"/>'
    '<g fill="none" stroke="black" stroke-width="8"><rect x="112" y="312" width="800" '
    'height="400"/><path id="wall" d="M512 312V712"/></g></svg>'
)


def drawing(*lines: tuple[int, int, int, int], size: int = 256) -> Image.Image:
    image = Image.new("RGB", (size, size), "white")
    for line in lines:
        ImageDraw.Draw(image).line(line, fill="black", width=3)
    return image


class MetricTests(unittest.TestCase):
    def test_identical_images_score_one(self) -> None:
        scores = compare(*[drawing((20, 20, 200, 20), (60, 20, 60, 200))] * 2)
        self.assertAlmostEqual(scores["ssim"], 1.0)
        self.assertEqual((scores["edge_f1"], scores["mae"]), (1.0, 0.0))

    def test_edge_score_exposes_a_blank_page_that_ssim_flatters(self) -> None:
        plan, blank = drawing((20, 20, 200, 20)), drawing()
        scores = compare(plan, blank)
        self.assertGreater(scores["ssim"], 0.8)
        self.assertEqual(scores["ssim"], scores["blank_ssim"])
        self.assertEqual(scores["edge_f1"], 0.0)

    def test_missing_and_invented_lines_both_cost(self) -> None:
        top, left = (20, 20, 200, 20), (60, 60, 60, 200)
        both = drawing(top, left)
        self.assertTrue(0.4 < edge_f1(both, drawing(top)) < 0.9)
        self.assertTrue(0.4 < edge_f1(drawing(top), both) < 0.9)

    def test_small_offsets_are_tolerated_but_large_ones_are_not(self) -> None:
        line = drawing((20, 50, 200, 50))
        self.assertGreater(edge_f1(line, drawing((20, 52, 200, 52))), 0.95)
        self.assertLess(edge_f1(line, drawing((20, 80, 200, 80))), 0.1)

    def test_ssim_matches_its_definition_on_a_single_window(self) -> None:
        rng = np.random.default_rng(0)
        a, b = rng.uniform(0, 255, (2, 8, 8))
        cov = ((a - a.mean()) * (b - b.mean())).mean()
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        expected = ((2 * a.mean() * b.mean() + c1) * (2 * cov + c2)) / (
            (a.mean() ** 2 + b.mean() ** 2 + c1) * (a.var() + b.var() + c2)
        )
        self.assertAlmostEqual(ssim(a, b), expected)

    def test_content_box_excludes_the_padding(self) -> None:
        self.assertEqual(content_box((200, 100), 1024), (0, 256, 1024, 768))
        self.assertEqual(content_box((100, 100), 1024), (0, 0, 1024, 1024))

    def test_pareto_front_drops_dominated_runs(self) -> None:
        def run(quality: float, tokens: float, latency: float) -> dict:
            return {"edge_f1": quality, "output_tokens": tokens, "elapsed_sec": latency}

        runs = [run(0.5, 100, 1), run(0.9, 900, 9), run(0.4, 200, 2), run(0.9, 900, 10)]
        self.assertEqual(pareto_front(runs), [True, True, False, False])


class FailureTests(unittest.TestCase):
    def test_browser_failure_explains_itself(self) -> None:
        failed = subprocess.CompletedProcess([], 1, b"", b"no usable sandbox")
        with mock.patch("subprocess.run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "no usable sandbox"):
                render_svg("<svg/>", 64, "chrome")

    def test_sandbox_is_disabled_only_for_root(self) -> None:
        failed = subprocess.CompletedProcess([], 1, b"", b"")
        for uid, expected in ((0, True), (1000, False)):
            with (
                self.subTest(uid=uid),
                mock.patch("os.geteuid", return_value=uid, create=True),
                mock.patch("subprocess.run", return_value=failed) as run,
            ):
                with self.assertRaises(RuntimeError):
                    render_svg("<svg/>", 64, "chrome")
                self.assertEqual("--no-sandbox" in run.call_args.args[0], expected)

    def test_sweep_report_is_refused_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "sweep.json")
            path.write_text('{"levels": []}')
            with self.assertRaisesRegex(ValueError, "--sweep"):
                evaluate_reports([path], "")


@unittest.skipUnless(BROWSER, "No Chromium-based browser found")
class RenderedTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_renders_at_the_requested_size_and_position(self) -> None:
        svg = '<svg viewBox="0 0 10 10"><rect x="5" width="5" height="10" fill="red"/></svg>'
        image = render_svg(svg, 256, BROWSER)
        self.assertEqual(image.size, (256, 256))
        self.assertEqual(image.getpixel((2, 253)), (255, 255, 255))
        self.assertEqual(image.getpixel((253, 253)), (255, 0, 0))

    def test_scripts_do_not_run_while_rendering(self) -> None:
        svg = (
            '<svg viewBox="0 0 10 10"><rect id="r" width="10" height="10" fill="lime"/>'
            "<script>document.getElementById('r').setAttribute('fill','red')</script></svg>"
        )
        self.assertEqual(render_svg(svg, 64, BROWSER).getpixel((32, 32)), (0, 255, 0))

    def test_reports_are_scored_and_ranked(self) -> None:
        # A 2:1 source image, as the model would see it once padded to a square.
        source = self.dir / "plan.png"
        render_svg(PLAN_SVG, 1024, BROWSER).crop((0, 256, 1024, 768)).save(source)
        outputs = {
            "full": PLAN_SVG,
            "partial": PLAN_SVG.replace('<path id="wall" d="M512 312V712"/>', ""),
            "nothing": None,
        }
        reports = []
        for tokens, (name, svg) in enumerate(outputs.items(), start=1):
            svg_path = self.dir / f"{name}.svg"
            if svg:
                svg_path.write_text(svg, encoding="utf-8")
            request = {
                "image": str(source),
                "svg_path": str(svg_path) if svg else None,
                "valid_svg": bool(svg),
                "output_tokens": 1000 // tokens,
                "elapsed_sec": 1.0 / tokens,
            }
            report = self.dir / f"{name}.json"
            report.write_text(json.dumps({"max_tokens": 1000 // tokens, "requests": [request]}))
            reports.append(report)

        runs = evaluate_reports(reports, BROWSER)["runs"]
        full, partial, nothing = (run["edge_f1"] for run in runs)
        self.assertGreater(full, 0.99)
        self.assertTrue(0.5 < partial < full)
        self.assertEqual(nothing, 0.0)
        self.assertEqual([run["valid_rate"] for run in runs], [1.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
