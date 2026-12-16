"""Engine behavior under load, failure, and cancellation, against a real local server."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from fake_vllm import SVG, FakeVLLM
from PIL import Image

from vectorstream.config import Settings
from vectorstream.engine import BatchSnapshot, InferenceEngine
from vectorstream.imaging import ImageSource
from vectorstream.results import summarize_session


class EngineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.image = self.dir / "plan.png"
        Image.new("RGB", (8, 8), "white").save(self.image)

    async def asyncSetUp(self) -> None:
        # unittest enables asyncio debug mode, which makes these tests ten times slower.
        asyncio.get_running_loop().set_debug(False)

    def engine(self, server: FakeVLLM, max_concurrency: int = 32) -> InferenceEngine:
        return InferenceEngine(
            Settings(
                vllm_base_url=server.url,
                output_dir=self.dir / "out",
                max_concurrency=max_concurrency,
            )
        )

    def sources(self, count: int) -> list[ImageSource]:
        return [ImageSource("file", str(self.image), f"plan{i}.png") for i in range(count)]

    async def run_batch(
        self, engine: InferenceEngine, sources: list[ImageSource]
    ) -> list[BatchSnapshot]:
        return [snap async for snap in engine.stream_batch(sources, 0.0, 100)]

    async def test_successful_batch_saves_files_and_zip(self) -> None:
        async with FakeVLLM() as server:
            final = (await self.run_batch(self.engine(server), self.sources(2)))[-1]
        self.assertTrue(final.is_final)
        self.assertEqual((final.status_kind, final.done_count, final.active_jobs), ("done", 2, 0))
        self.assertEqual([s["status"] for s in final.slots], ["Valid SVG"] * 2)
        assert final.download_files is not None
        with zipfile.ZipFile(final.download_files[0]) as zf:
            self.assertEqual(zf.namelist(), ["01_plan0.svg", "02_plan1.svg"])

    async def test_repaired_status_means_the_saved_file_is_repaired(self) -> None:
        async with FakeVLLM(SVG.replace("</g>", "")) as server:
            final = (await self.run_batch(self.engine(server), self.sources(1)))[-1]
        slot = final.slots[0]
        self.assertEqual(slot["status"], "Repaired SVG")
        ElementTree.parse(slot["file_path"])

    async def test_concurrency_limit_holds_within_a_batch(self) -> None:
        async with FakeVLLM(delay=0.01, hold_until=3) as server:
            snaps = await self.run_batch(self.engine(server, max_concurrency=3), self.sources(9))
        engine_log = self.dir / "out" / "requests.jsonl"
        self.assertEqual(server.peak_running, 3)
        self.assertEqual(summarize_session(engine_log)["peak_parallel"], 3)
        self.assertEqual(server.completed, 9)
        self.assertLessEqual(max(s.active_jobs for s in snaps), 3)
        running = {s.status for s in snaps if not s.is_final}
        self.assertNotIn("Running 9 Parallel", running)

    async def test_concurrency_limit_is_shared_between_batches(self) -> None:
        async with FakeVLLM(delay=0.01, hold_until=3) as server:
            engine = self.engine(server, max_concurrency=3)
            await asyncio.gather(*(self.run_batch(engine, self.sources(4)) for _ in range(3)))
        self.assertEqual(server.peak_running, 3)
        self.assertEqual(server.completed, 12)

    async def test_one_failure_does_not_sink_the_batch(self) -> None:
        async with FakeVLLM(fail_requests=frozenset({0})) as server:
            final = (await self.run_batch(self.engine(server, 1), self.sources(3)))[-1]
        self.assertEqual(final.status, "Done (2/3 OK)")
        self.assertEqual([s["status_kind"] for s in final.slots], ["err", "done", "done"])
        self.assertIn("engine is unhappy", final.slots[0]["error"])

    async def test_every_request_is_logged_without_identifying_anyone(self) -> None:
        async with FakeVLLM(delay=0.02, fail_requests=frozenset({1})) as server:
            engine = self.engine(server, max_concurrency=1)
            await self.run_batch(engine, self.sources(3))
        text = engine.request_log.read_text()
        first, second, third = (json.loads(line) for line in text.splitlines())
        self.assertEqual(
            [r["outcome"] for r in (first, second, third)], ["completed", "failed", "completed"]
        )
        self.assertGreater(third["queue_sec"], first["elapsed_sec"])
        self.assertTrue(0 < first["prep_sec"] < first["ttft_sec"] < first["elapsed_sec"])
        self.assertNotIn("plan", text)

    async def test_failures_release_their_concurrency_slot(self) -> None:
        async with FakeVLLM(status=400) as server:
            engine = self.engine(server, max_concurrency=1)
            final = (await self.run_batch(engine, self.sources(4)))[-1]
        self.assertEqual((final.status, final.active_jobs), ("Batch Failed", 0))
        self.assertIsNone(final.download_files)

    async def test_unreachable_server_is_reported(self) -> None:
        async with FakeVLLM() as server:
            engine = self.engine(server)
        final = (await self.run_batch(engine, self.sources(1)))[-1]
        self.assertEqual(final.slots[0]["status"], "Error: APIConnectionError")

    async def test_connection_lost_mid_stream_is_an_error(self) -> None:
        async with FakeVLLM(drop_after=4) as server:
            final = (await self.run_batch(self.engine(server), self.sources(1)))[-1]
        self.assertEqual(final.slots[0]["status_kind"], "err")
        self.assertIsNone(final.slots[0]["file_path"])

    async def test_output_without_svg_is_an_error(self) -> None:
        async with FakeVLLM("I cannot draw that.") as server:
            final = (await self.run_batch(self.engine(server), self.sources(1)))[-1]
        self.assertEqual(final.slots[0]["status"], "No SVG Found")

    async def test_unreadable_image_never_reaches_the_server(self) -> None:
        self.image.write_bytes(b"not an image")
        async with FakeVLLM() as server:
            final = (await self.run_batch(self.engine(server), self.sources(1)))[-1]
        self.assertEqual(final.slots[0]["status"], "Error: UnidentifiedImageError")
        self.assertEqual(server.images, [])

    async def test_private_url_is_refused(self) -> None:
        async with FakeVLLM() as server:
            source = ImageSource("url", server.url + "/x.png", "x.png")
            final = (await self.run_batch(self.engine(server), [source]))[-1]
        self.assertIn("non-public address", final.slots[0]["error"])
        self.assertEqual(server.images, [])

    async def test_stopping_a_batch_aborts_running_and_queued_requests(self) -> None:
        async with FakeVLLM(SVG * 50, delay=0.05) as server:
            engine = self.engine(server, max_concurrency=2)
            stream = engine.stream_batch(self.sources(6), 0.0, 100)
            async for _ in stream:
                if server.running == 2:
                    break
            await stream.aclose()
            for _ in range(100):
                if server.running == 0:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual((server.aborted, server.completed), (2, 0))
            self.assertEqual(len(server.images), 2)
            self.assertEqual(engine.active_requests, 0)

            # The slots held by cancelled requests must be usable again.
            server.text, server.delay = SVG, 0.0
            final = (await self.run_batch(engine, self.sources(2)))[-1]
        self.assertEqual(final.status_kind, "done")


if __name__ == "__main__":
    unittest.main()
