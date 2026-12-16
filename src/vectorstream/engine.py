"""Async parallel inference engine driving vLLM OpenAI-compatible streaming."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
import zipfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vectorstream.config import Settings
from vectorstream.imaging import (
    ImageSource,
    PublicOnlyTransport,
    encode_image_2048,
    encode_image_bytes_2048,
    fetch_image_bytes,
)
from vectorstream.svg_stream import SvgStream, extract_clean_final_svg

if TYPE_CHECKING:
    import httpx
    from openai import AsyncOpenAI


@dataclass
class SlotState:
    """Per-image streaming telemetry and SVG output state."""

    idx: int
    filename: str
    source_desc: str = ""
    status: str = "Queued"
    status_kind: str = "idle"
    raw_text: str = ""
    live_svg: str | None = None
    clean_svg: str | None = None
    elem_count: int = 0
    layer: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    ttft: float | None = None
    queue_time: float = 0.0  # waiting for a free stream; not part of ttft or elapsed
    prep_time: float = 0.0  # fetching and encoding the image; part of both
    elapsed: float = 0.0
    decode_tps: float = 0.0
    overall_tps: float = 0.0
    is_done: bool = False
    is_valid: bool = False
    file_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "idx": self.idx,
            "filename": self.filename,
            "source_desc": self.source_desc,
            "status": self.status,
            "status_kind": self.status_kind,
            "raw_text": self.raw_text,
            "live_svg": self.live_svg,
            "clean_svg": self.clean_svg,
            "elem_count": self.elem_count,
            "layer": self.layer,
            "in_tokens": self.in_tokens,
            "out_tokens": self.out_tokens,
            "ttft": self.ttft,
            "elapsed": self.elapsed,
            "decode_tps": self.decode_tps,
            "overall_tps": self.overall_tps,
            "is_done": self.is_done,
            "is_valid": self.is_valid,
            "file_path": self.file_path,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class BatchSnapshot:
    """Aggregated telemetry snapshot emitted during a parallel batch run."""

    status: str
    status_kind: str
    agg_tps: float
    avg_decode_tps: float
    out_tokens: int
    in_tokens: int
    avg_ttft: float | None
    elapsed: float
    total_elems: int
    done_count: int
    batch_size: int
    active_jobs: int
    slots: list[dict]
    download_files: list[str] | None
    is_final: bool


def _safe_stem(filename: str, fallback_idx: int) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem)[:40] or f"image_{fallback_idx}"


class InferenceEngine:
    """Coordinates parallel Image-to-SVG requests against a vLLM server."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.active_requests = 0
        # Shared by every batch, so this bounds total load on the server and preprocessing memory.
        self._request_slots = asyncio.Semaphore(settings.max_concurrency)
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        self.request_log = settings.output_dir / "requests.jsonl"

    async def _run_when_free(self, slot: SlotState, *args) -> None:
        submitted = time.perf_counter()
        async with self._request_slots:
            slot.queue_time = time.perf_counter() - submitted
            started_at = time.time()
            try:
                await self.run_single_slot(slot, *args)
            finally:
                self._log_request(slot, started_at)

    def _log_request(self, slot: SlotState, started_at: float) -> None:
        """Append timings to a log covering every visitor. Nothing identifies them or the image."""
        if slot.status == "Stopped":
            outcome = "stopped"
        else:
            outcome = "failed" if slot.error or not slot.out_tokens else "completed"
        record = {
            "started_at": started_at,
            "finished_at": time.time(),
            "outcome": outcome,
            "valid_svg": slot.is_valid,
            "queue_sec": slot.queue_time,
            "prep_sec": slot.prep_time,
            "ttft_sec": slot.ttft,
            "elapsed_sec": slot.elapsed,
            "input_tokens": slot.in_tokens,
            "output_tokens": slot.out_tokens,
        }
        with self.request_log.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")

    async def run_single_slot(
        self,
        slot: SlotState,
        source: ImageSource,
        temperature: float,
        max_tokens: int,
        run_uid: str,
        batch_size: int,
        fetch_client: httpx.AsyncClient,
        vllm_client: AsyncOpenAI,
    ) -> None:
        """Fetch, preprocess, stream, parse, and persist one SVG generation slot."""
        import httpx as httpx_mod

        self.active_requests += 1
        t0 = time.perf_counter()
        first_token_time: float | None = None
        chunks: list[str] = []
        live = SvgStream(f"b{run_uid}_s{slot.idx}_")
        parsed_chunks = 0
        chunk_tokens = 0
        last_parse_t = 0.0
        parse_interval = 0.14 if batch_size <= 4 else (0.28 if batch_size <= 10 else 0.42)

        try:
            slot.status_kind = "live"
            if source.kind == "url":
                slot.status = "Fetching URL"
                raw_bytes = await fetch_image_bytes(
                    fetch_client, source.value, max_bytes=self.settings.max_image_bytes
                )
                slot.status = "Encoding 2048px"
                data_url = await asyncio.to_thread(encode_image_bytes_2048, raw_bytes)
            else:
                slot.status = "Encoding 2048px"
                data_url = await asyncio.to_thread(encode_image_2048, source.value)

            slot.status = "Prefilling"
            slot.elapsed = slot.prep_time = time.perf_counter() - t0

            stream = await vllm_client.chat.completions.create(
                model=self.settings.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": "SVG:"},
                        ],
                    }
                ],
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                stream=True,
                extra_body={
                    "stream_options": {
                        "include_usage": True,
                        "continuous_usage_stats": True,
                    }
                },
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        slot.ttft = first_token_time - t0
                        slot.status = "Drawing Live"
                    chunks.append(chunk.choices[0].delta.content)
                    chunk_tokens += 1

                if chunk.usage is not None:
                    if chunk.usage.prompt_tokens:
                        slot.in_tokens = chunk.usage.prompt_tokens
                    if chunk.usage.completion_tokens is not None:
                        slot.out_tokens = chunk.usage.completion_tokens

                now = time.perf_counter()
                slot.elapsed = max(now - t0, 1e-6)
                eff_out = max(slot.out_tokens, chunk_tokens)
                slot.out_tokens = eff_out
                if first_token_time is not None:
                    decode_dt = max(now - first_token_time, 1e-6)
                    slot.decode_tps = eff_out / decode_dt
                slot.overall_tps = eff_out / slot.elapsed

                if now - last_parse_t >= parse_interval:
                    slot.raw_text = "".join(chunks)
                    live.feed("".join(chunks[parsed_chunks:]))
                    parsed_chunks = len(chunks)
                    slot.live_svg = live.render()
                    slot.elem_count = live.elem_count
                    slot.layer = live.layer
                    last_parse_t = now

            # Finalize slot
            slot.raw_text = "".join(chunks)
            now = time.perf_counter()
            slot.elapsed = max(now - t0, 1e-6)
            eff_out = max(slot.out_tokens, chunk_tokens)
            slot.out_tokens = eff_out
            if first_token_time is None:
                slot.ttft = slot.elapsed
                decode_dt = slot.elapsed
            else:
                slot.ttft = first_token_time - t0
                decode_dt = max(now - first_token_time, 1e-6)
            slot.decode_tps = eff_out / decode_dt
            slot.overall_tps = eff_out / slot.elapsed

            clean_svg, is_valid = extract_clean_final_svg(slot.raw_text)
            live.feed("".join(chunks[parsed_chunks:]))

            slot.clean_svg = clean_svg
            slot.live_svg = live.render()
            slot.elem_count = live.elem_count
            slot.layer = live.layer
            slot.is_valid = is_valid

            if clean_svg:
                self.settings.output_dir.mkdir(parents=True, exist_ok=True)
                stem = _safe_stem(slot.filename, slot.idx + 1)
                out_file = self.settings.output_dir / f"{stem}_{run_uid}_{slot.idx + 1}.svg"
                out_file.write_text(clean_svg, encoding="utf-8")
                slot.file_path = str(out_file)

            if is_valid:
                slot.status = "Valid SVG"
                slot.status_kind = "done"
            elif clean_svg:
                slot.status = "Repaired SVG"
                slot.status_kind = "warn"
            else:
                slot.status = "No SVG Found"
                slot.status_kind = "err"
        except asyncio.CancelledError:
            slot.status = "Stopped"
            slot.status_kind = "warn"
            raise
        except httpx_mod.HTTPStatusError as exc:
            slot.error = f"HTTP {exc.response.status_code} fetching {source.value}"
            slot.status = f"HTTP {exc.response.status_code}"
            slot.status_kind = "err"
        except Exception as exc:
            slot.error = str(exc)
            slot.status = f"Error: {type(exc).__name__}"
            slot.status_kind = "err"
        finally:
            slot.is_done = True
            self.active_requests = max(0, self.active_requests - 1)

    async def stream_batch(
        self,
        sources: list[ImageSource],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[BatchSnapshot]:
        """Execute a batch of image sources concurrently and yield live progress snapshots."""
        import httpx
        from openai import AsyncOpenAI

        run_uid = uuid.uuid4().hex[:6]
        batch_size = len(sources)
        slots = [
            SlotState(idx=i, filename=src.label, source_desc=src.value)
            for i, src in enumerate(sources)
        ]
        t_batch_start = time.perf_counter()

        fetch_client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=15.0),
            transport=PublicOnlyTransport(
                # Connections are pooled by IP, so reuse could cross between hostnames.
                httpx.AsyncHTTPTransport(limits=httpx.Limits(max_keepalive_connections=0))
            ),
            follow_redirects=True,
            headers={
                "User-Agent": "VectorStream/0.1 (+https://github.com/mourdhwajkumar10-ai/vectorstream)",
                "Accept": "image/*,*/*;q=0.8",
            },
        )
        vllm_http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(6000.0, connect=30.0),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        )

        tasks: list[asyncio.Task] = []
        try:
            async with fetch_client, AsyncOpenAI(
                base_url=self.settings.vllm_base_url,
                api_key=self.settings.api_key,
                http_client=vllm_http_client,
            ) as vllm_client:
                tasks = [
                    asyncio.create_task(
                        self._run_when_free(
                            slot,
                            src,
                            temperature,
                            max_tokens,
                            run_uid,
                            batch_size,
                            fetch_client,
                            vllm_client,
                        )
                    )
                    for slot, src in zip(slots, sources, strict=True)
                ]

                while True:
                    all_done = all(t.done() for t in tasks)
                    now = time.perf_counter()
                    wall = max(now - t_batch_start, 1e-6)

                    total_out = sum(s.out_tokens for s in slots)
                    total_in = sum(s.in_tokens for s in slots)
                    total_elems = sum(s.elem_count for s in slots)
                    done_count = sum(1 for s in slots if s.is_done)
                    running = sum(1 for s in slots if s.status_kind == "live")
                    ttfts = [s.ttft for s in slots if s.ttft is not None]
                    avg_ttft = (sum(ttfts) / len(ttfts)) if ttfts else None
                    active_decodes = [s.decode_tps for s in slots if s.decode_tps > 0]
                    avg_decode_tps = (
                        sum(active_decodes) / len(active_decodes) if active_decodes else 0.0
                    )
                    agg_tps = total_out / wall
                    snap_slots = [s.to_dict() for s in slots]

                    if all_done:
                        download_list = self._package_downloads(slots, run_uid)
                        err_count = sum(1 for s in slots if s.status_kind == "err")
                        if err_count == 0:
                            final_status = f"Complete ({batch_size}/{batch_size} SVGs)"
                            final_kind = "done"
                        elif err_count < batch_size:
                            final_status = f"Done ({batch_size - err_count}/{batch_size} OK)"
                            final_kind = "warn"
                        else:
                            final_status = "Batch Failed"
                            final_kind = "err"

                        yield BatchSnapshot(
                            status=final_status,
                            status_kind=final_kind,
                            agg_tps=agg_tps,
                            avg_decode_tps=avg_decode_tps,
                            out_tokens=total_out,
                            in_tokens=total_in,
                            avg_ttft=avg_ttft,
                            elapsed=wall,
                            total_elems=total_elems,
                            done_count=done_count,
                            batch_size=batch_size,
                            active_jobs=self.active_requests,
                            slots=snap_slots,
                            download_files=download_list,
                            is_final=True,
                        )
                        break

                    yield BatchSnapshot(
                        status=f"Running {running} Parallel",
                        status_kind="live",
                        agg_tps=agg_tps,
                        avg_decode_tps=avg_decode_tps,
                        out_tokens=total_out,
                        in_tokens=total_in,
                        avg_ttft=avg_ttft,
                        elapsed=wall,
                        total_elems=total_elems,
                        done_count=done_count,
                        batch_size=batch_size,
                        active_jobs=self.active_requests,
                        slots=snap_slots,
                        download_files=None,
                        is_final=False,
                    )

                    total_chars = sum(len(s.raw_text) for s in slots)
                    sleep_dt = (
                        0.18
                        if total_chars < 40_000
                        else (0.35 if total_chars < 150_000 else 0.55)
                    )
                    if total_chars > 400_000:  # every update resends all drawings, to phones too
                        sleep_dt = 1.0
                    await asyncio.sleep(sleep_dt)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    def _package_downloads(self, slots: list[SlotState], run_uid: str) -> list[str] | None:
        saved_files = [s.file_path for s in slots if s.file_path]
        if not saved_files:
            return None
        if len(saved_files) == 1:
            return saved_files

        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.settings.output_dir / f"vectorstream_batch_{run_uid}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for s in slots:
                if s.file_path:
                    stem = _safe_stem(s.filename, s.idx + 1)
                    zf.write(s.file_path, arcname=f"{s.idx + 1:02d}_{stem}.svg")
        return [str(zip_path)] + saved_files
