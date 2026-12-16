"""Headless throughput and latency benchmark CLI.

Runs one parallel batch by default. `--sweep` instead holds a series of concurrency levels, with
cold and warm caches measured separately, to find where the server saturates.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from vectorstream.config import Settings
from vectorstream.imaging import encode_image_2048, pad_to_2048, png_data_url
from vectorstream.svg_stream import extract_clean_final_svg

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from PIL import Image

# A level that adds less throughput than this over the best so far is treated as saturated.
_MEANINGFUL_GAIN = 1.05


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


async def _stream_request(
    client: AsyncOpenAI,
    data_url: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
) -> dict:
    """Stream one request to completion and time it."""
    t0 = time.perf_counter()
    first_token_time: float | None = None
    chunks: list[str] = []
    input_tokens = 0
    output_tokens = 0

    stream = await client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "SVG:"},
                ],
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            chunks.append(chunk.choices[0].delta.content)
        if chunk.usage is not None:
            input_tokens = chunk.usage.prompt_tokens
            output_tokens = chunk.usage.completion_tokens

    elapsed = time.perf_counter() - t0
    ttft = (first_token_time - t0) if first_token_time else elapsed
    return {
        "text": "".join(chunks),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "ttft": ttft,
        "elapsed": elapsed,
    }


async def infer_one(
    client: AsyncOpenAI,
    req_id: int,
    image_path: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
    out_dir: Path,
) -> dict:
    """Run a single streaming Image-to-SVG request and collect latency/token metrics."""
    data_url = await asyncio.to_thread(encode_image_2048, image_path)
    result = await _stream_request(client, data_url, model_name, temperature, max_tokens)
    raw_text, ttft, elapsed = result["text"], result["ttft"], result["elapsed"]
    output_tokens = result["output_tokens"]
    decode_time = max(elapsed - ttft, 1e-6)
    svg, is_valid = extract_clean_final_svg(raw_text)

    (out_dir / f"req_{req_id}_raw.txt").write_text(raw_text, encoding="utf-8")
    svg_path = out_dir / f"req_{req_id}.svg"
    if svg:
        svg_path.write_text(svg, encoding="utf-8")

    return {
        "req_id": req_id,
        "image": image_path,
        "svg_path": str(svg_path) if svg else None,
        "valid_svg": is_valid,
        "input_tokens": result["input_tokens"],
        "output_tokens": output_tokens,
        "ttft_sec": round(ttft, 3),
        "elapsed_sec": round(elapsed, 3),
        "tokens_per_sec": round(output_tokens / max(elapsed, 1e-6), 2),
        "decode_tokens_per_sec": round(output_tokens / decode_time, 2),
        "svg_bytes": len(svg.encode("utf-8")) if svg else 0,
    }


async def run_parallel_benchmark(
    image_paths: list[str],
    base_url: str,
    api_key: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
    out_dir: Path,
    report_path: Path,
) -> dict:
    """Execute concurrent requests and print/save throughput and latency statistics."""
    from openai import AsyncOpenAI

    out_dir.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=6000)

    t_batch_start = time.perf_counter()
    try:
        tasks = [
            infer_one(client, i, p, model_name, temperature, max_tokens, out_dir)
            for i, p in enumerate(image_paths)
        ]
        results = await asyncio.gather(*tasks)
    finally:
        await client.close()
    total_wall = time.perf_counter() - t_batch_start

    total_in = sum(r["input_tokens"] for r in results)
    total_out = sum(r["output_tokens"] for r in results)
    valid_count = sum(1 for r in results if r["valid_svg"])
    batch_tps = total_out / max(total_wall, 1e-6)
    ttfts = sorted(r["ttft_sec"] for r in results)

    print(
        f"\n{'ID':<4} {'Valid':<6} {'In Tok':<8} {'Out Tok':<9} "
        f"{'TTFT(s)':<9} {'Total(s)':<10} {'Tok/s':<8} {'Decode Tok/s'}"
    )
    print("-" * 76)
    for r in results:
        print(
            f"{r['req_id']:<4} {str(r['valid_svg']):<6} {r['input_tokens']:<8} "
            f"{r['output_tokens']:<9} {r['ttft_sec']:<9} {r['elapsed_sec']:<10} "
            f"{r['tokens_per_sec']:<8} {r['decode_tokens_per_sec']}"
        )

    summary = {
        "concurrency": len(image_paths),
        "max_tokens": max_tokens,
        "valid_svgs": valid_count,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "wall_clock_sec": round(total_wall, 3),
        "aggregate_tokens_per_sec": round(batch_tps, 2),
        "ttft_p50_sec": round(_percentile(ttfts, 0.50), 3),
        "ttft_p95_sec": round(_percentile(ttfts, 0.95), 3),
        "requests": results,
    }

    print("-" * 76)
    print(f"Concurrency:            {summary['concurrency']} parallel requests")
    print(f"Valid SVGs:             {valid_count}/{summary['concurrency']}")
    print(f"Total Input Tokens:     {total_in}")
    print(f"Total Output Tokens:    {total_out}")
    print(f"TTFT p50 / p95:         {summary['ttft_p50_sec']} s / {summary['ttft_p95_sec']} s")
    print(f"Wall-Clock Time:        {summary['wall_clock_sec']:.2f} s")
    print(f"Aggregate Throughput:   {summary['aggregate_tokens_per_sec']:.2f} output tokens/sec")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved SVGs to {out_dir}/ and metrics to {report_path}")
    return summary


def uncached_copy(image: Image.Image) -> Image.Image:
    """Copy an image with two random pixels, so no server-side cache can recognize it."""
    copy = image.copy()
    for x in (0, 1):
        copy.putpixel((x, 0), tuple(secrets.token_bytes(3)))
    return copy


def saturation_point(rows: list[dict]) -> int | None:
    """The concurrency beyond which throughput stopped improving, or None if it never did."""
    if not rows:
        return None
    best = rows[0]
    for row in rows[1:]:
        if row["output_tokens_per_sec"] < best["output_tokens_per_sec"] * _MEANINGFUL_GAIN:
            return best["concurrency"]
        best = row
    return None


def _percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {f"p{p}": round(_percentile(ordered, p / 100), 4) for p in (50, 90, 95, 99)}


async def _run_level(
    client: AsyncOpenAI,
    data_urls: list[str],
    concurrency: int,
    cache: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
) -> dict:
    """Send every request while keeping exactly `concurrency` of them in flight."""
    pending = iter(data_urls)
    results: list[dict] = []
    errors: list[str] = []

    async def worker() -> None:
        for data_url in pending:
            try:
                results.append(
                    await _stream_request(client, data_url, model_name, temperature, max_tokens)
                )
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    if not results:
        raise RuntimeError(f"At concurrency {concurrency}, every request failed: {errors[0]}")

    return {
        "cache": cache,
        "concurrency": concurrency,
        "requests": len(data_urls),
        "errors": len(errors),
        "first_error": errors[0] if errors else None,
        "wall_clock_sec": round(wall, 3),
        "output_tokens_per_sec": round(sum(r["output_tokens"] for r in results) / wall, 2),
        "ttft_sec": _percentiles([r["ttft"] for r in results]),
        # Per request rather than per chunk, since a chunk may carry more than one token.
        "tpot_ms": _percentiles(
            [
                1000 * (r["elapsed"] - r["ttft"]) / (r["output_tokens"] - 1)
                for r in results
                if r["output_tokens"] > 1
            ]
        ),
        "e2e_sec": _percentiles([r["elapsed"] for r in results]),
    }


async def run_sweep(
    image_paths: list[str],
    levels: list[int],
    requests_per_level: int,
    base_url: str,
    api_key: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
    report_path: Path,
) -> dict:
    """Measure latency percentiles at each concurrency level, cold cache then warm cache."""
    from openai import AsyncOpenAI
    from PIL import Image

    if max(levels) > requests_per_level:
        raise ValueError(
            f"Concurrency {max(levels)} needs at least that many requests per level, "
            f"but --requests is {requests_per_level}."
        )
    images = []
    for path in image_paths:
        with Image.open(path) as img:
            images.append(pad_to_2048(img))
    warm_urls = [png_data_url(img) for img in images]
    request = (model_name, temperature, max_tokens)
    rows: list[dict] = []

    def save_report() -> dict:
        report = {
            "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "images": [Path(p).name for p in image_paths],
            "saturation_concurrency": {
                cache: saturation_point([r for r in rows if r["cache"] == cache])
                for cache in ("cold", "warm")
            },
            "levels": rows,
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    print(
        f"{'Cache':<6} {'Conc':>4} {'Reqs':>5} {'Err':>4} {'Tok/s':>9}  "
        f"{'TTFT s p50/p90/p95/p99':<28} {'TPOT ms p50/p90/p95/p99':<28} "
        "E2E s p50/p90/p95/p99"
    )
    # Retries would hide failures and inflate latency.
    async with AsyncOpenAI(
        base_url=base_url, api_key=api_key, timeout=6000, max_retries=0
    ) as client:
        for cache in ("cold", "warm"):
            if cache == "warm":
                for url in warm_urls:
                    await _stream_request(client, url, model_name, temperature, 1)
            for level in levels:
                # Encoded before the clock starts so client CPU doesn't count as server latency.
                if cache == "warm":
                    urls = [warm_urls[i % len(warm_urls)] for i in range(requests_per_level)]
                else:
                    urls = [
                        await asyncio.to_thread(
                            lambda img: png_data_url(uncached_copy(img)), images[i % len(images)]
                        )
                        for i in range(requests_per_level)
                    ]
                row = await _run_level(client, urls, level, cache, *request)
                rows.append(row)
                report = save_report()  # after every level, so a later failure loses nothing
                cells = [
                    "/".join(f"{v:.2f}" for v in row[m].values())
                    for m in ("ttft_sec", "tpot_ms", "e2e_sec")
                ]
                print(
                    f"{cache:<6} {level:>4} {row['requests']:>5} {row['errors']:>4} "
                    f"{row['output_tokens_per_sec']:>9.1f}  {cells[0]:<28} {cells[1]:<28} {cells[2]}"
                )

    for cache, level in report["saturation_concurrency"].items():
        found = f"saturates at concurrency {level}" if level else "did not saturate; raise --sweep"
        print(f"{cache} cache: {found}")
    if requests_per_level < 100:
        print("Note: p99 is not meaningful with fewer than 100 requests per level.")
    print(f"Saved metrics to {report_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        prog="vectorstream-bench",
        description="Run parallel Image-to-SVG throughput and latency benchmarks against vLLM.",
    )
    parser.add_argument("images", nargs="+", help="One or more input image paths.")
    parser.add_argument("--base-url", default=settings.vllm_base_url, help="vLLM OpenAI API base URL.")
    parser.add_argument("--api-key", default=settings.api_key, help="API key (default: EMPTY).")
    parser.add_argument("--model", default=settings.model_name, help="Served model name.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0-0.3 CAD/diagrams, 0.5-0.8 photos).",
    )
    parser.add_argument("--max-tokens", type=int, default=30000, help="Max generation tokens.")
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat the provided image list N times to test higher concurrency.",
    )
    parser.add_argument(
        "--sweep",
        type=lambda text: [int(level) for level in text.split(",")],
        metavar="1,2,4,...",
        help="Measure these concurrency levels with cold and warm caches. Replaces --repeat.",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=100,
        help="Requests per concurrency level in a sweep (default: 100, the minimum for p99).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/bench_svgs"),
        help="Directory for generated SVGs and raw text outputs.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/benchmark_results.json"),
        help="Path to write JSON benchmark report.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.sweep:
        asyncio.run(
            run_sweep(
                image_paths=args.images,
                levels=args.sweep,
                requests_per_level=args.requests,
                base_url=args.base_url,
                api_key=args.api_key,
                model_name=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                report_path=args.report,
            )
        )
        return
    expanded = args.images * max(1, args.repeat)
    asyncio.run(
        run_parallel_benchmark(
            image_paths=expanded,
            base_url=args.base_url,
            api_key=args.api_key,
            model_name=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            out_dir=args.output_dir,
            report_path=args.report,
        )
    )


if __name__ == "__main__":
    main()
