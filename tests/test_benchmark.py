"""The benchmark must generate the load it claims and report it honestly."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from fake_vllm import FakeVLLM
from PIL import Image, ImageChops

from vectorstream.benchmark import (
    _percentile,
    run_parallel_benchmark,
    run_sweep,
    saturation_point,
    uncached_copy,
)


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.image = self.dir / "plan.png"
        Image.new("RGB", (8, 8), "white").save(self.image)

    async def asyncSetUp(self) -> None:
        asyncio.get_running_loop().set_debug(False)

    async def sweep(self, server: FakeVLLM, levels: list[int], requests: int) -> dict:
        return await run_sweep(
            image_paths=[str(self.image)],
            levels=levels,
            requests_per_level=requests,
            base_url=server.url,
            api_key="EMPTY",
            model_name="m",
            temperature=0.0,
            max_tokens=100,
            report_path=self.dir / "sweep.json",
        )

    async def test_sweep_holds_each_concurrency_level(self) -> None:
        async with FakeVLLM(delay=0.01, hold_until=3) as server:
            report = await self.sweep(server, [3], requests=7)
        self.assertEqual(server.peak_running, 3)
        self.assertEqual([r["cache"] for r in report["levels"]], ["cold", "warm"])
        for row in report["levels"]:
            self.assertEqual((row["concurrency"], row["requests"], row["errors"]), (3, 7, 0))
            for metric in ("ttft_sec", "tpot_ms", "e2e_sec"):
                self.assertLessEqual(row[metric]["p50"], row[metric]["p95"])
                self.assertLessEqual(row[metric]["p95"], row[metric]["p99"])
                self.assertGreater(row[metric]["p50"], 0)
        self.assertEqual(json.loads((self.dir / "sweep.json").read_text()), report)

    async def test_cold_images_are_unique_and_warm_images_are_primed(self) -> None:
        async with FakeVLLM() as server:
            await self.sweep(server, [2], requests=4)
        cold, primer, warm = server.images[:4], server.images[4], server.images[5:]
        self.assertEqual(len(set(cold)), 4)
        self.assertEqual(set(warm), {primer})
        self.assertNotIn(primer, cold)

    async def test_failures_are_counted_not_hidden_by_retries(self) -> None:
        async with FakeVLLM(fail_requests=frozenset({1})) as server:
            report = await self.sweep(server, [1], requests=3)
        self.assertEqual([r["errors"] for r in report["levels"]], [1, 0])
        self.assertEqual(len(server.images), 3 + 1 + 3)

    async def test_level_where_everything_fails_is_still_reported(self) -> None:
        async with FakeVLLM(status=400) as server:
            with self.assertRaisesRegex(RuntimeError, "every request failed"):
                await self.sweep(server, [1], requests=2)

    async def test_levels_before_a_failure_are_saved(self) -> None:
        async with FakeVLLM(fail_requests=frozenset({2, 3})) as server:
            with self.assertRaisesRegex(RuntimeError, "every request failed"):
                await self.sweep(server, [1, 2], requests=2)
        report = json.loads((self.dir / "sweep.json").read_text())
        self.assertEqual([r["concurrency"] for r in report["levels"]], [1])

    async def test_level_that_cannot_be_reached_is_refused(self) -> None:
        async with FakeVLLM() as server:
            with self.assertRaisesRegex(ValueError, "--requests"):
                await self.sweep(server, [1, 16], requests=4)
        self.assertEqual(server.images, [])

    async def test_single_run_records_what_fidelity_scoring_needs(self) -> None:
        async with FakeVLLM() as server:
            report = await run_parallel_benchmark(
                image_paths=[str(self.image)],
                base_url=server.url,
                api_key="EMPTY",
                model_name="m",
                temperature=0.0,
                max_tokens=100,
                out_dir=self.dir / "svgs",
                report_path=self.dir / "run.json",
            )
        self.assertEqual(report["max_tokens"], 100)
        self.assertTrue(Path(report["requests"][0]["svg_path"]).is_file())

    def test_uncached_copy_is_visually_the_same_image(self) -> None:
        image = Image.new("RGB", (64, 64), "white")
        changed = ImageChops.difference(image, uncached_copy(image)).getbbox()
        assert changed is not None
        self.assertLessEqual(changed[2] * changed[3], 4)

    def test_percentile_interpolates(self) -> None:
        self.assertEqual(_percentile([0.0, 10.0], 0.5), 5.0)
        self.assertAlmostEqual(_percentile([float(i) for i in range(101)], 0.99), 99.0)

    def test_saturation_is_the_last_level_that_still_helped(self) -> None:
        def rows(*tps: float) -> list[dict]:
            levels = zip([1, 2, 4, 8], tps, strict=False)
            return [{"concurrency": c, "output_tokens_per_sec": t} for c, t in levels]

        self.assertEqual(saturation_point(rows(100, 190, 350, 352)), 4)
        self.assertIsNone(saturation_point(rows(100, 190, 350, 600)))


if __name__ == "__main__":
    unittest.main()
