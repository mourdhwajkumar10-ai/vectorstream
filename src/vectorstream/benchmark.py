"""Headless AsyncOpenAI parallel throughput and latency benchmark CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from vectorstream.config import Settings
from vectorstream.imaging import encode_image_2048
from vectorstream.svg_stream import extract_clean_final_svg

if TYPE_CHECKING:
    from openai import AsyncOpenAI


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
    decode_time = max(elapsed - ttft, 1e-6)
    raw_text = "".join(chunks)
    svg, is_valid = extract_clean_final_svg(raw_text)

    (out_dir / f"req_{req_id}_raw.txt").write_text(raw_text, encoding="utf-8")
    if svg:
        (out_dir / f"req_{req_id}.svg").write_text(svg, encoding="utf-8")

    return {
        "req_id": req_id,
        "image": image_path,
        "valid_svg": is_valid,
        "input_tokens": input_tokens,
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
