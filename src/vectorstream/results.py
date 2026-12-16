"""Turns raw studio and benchmark files into a summary that states how each number was measured."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

from vectorstream.benchmark import _percentiles


def summarize_session(log_path: Path) -> dict:
    """Summarize real studio traffic, from every visitor, out of the engine's request log."""
    lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.is_file() else []
    records = [json.loads(line) for line in lines]
    done = [r for r in records if r["outcome"] == "completed"]
    summary: dict = {
        outcome: sum(r["outcome"] == outcome for r in records)
        for outcome in ("completed", "failed", "stopped")
    }
    if not done:
        return summary

    # Idle gaps between visitors would understate the server, so only busy time counts.
    spans = sorted((r["started_at"], r["finished_at"]) for r in done)
    busy, covered_until = 0.0, spans[0][0]
    for start, end in spans:
        busy += max(0.0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    peak = max(sum(start <= moment < end for start, end in spans) for moment, _ in spans)

    return {
        **summary,
        "peak_parallel": peak,
        "output_tokens": sum(r["output_tokens"] for r in done),
        "output_tokens_per_sec": round(sum(r["output_tokens"] for r in done) / busy, 2),
        "images_per_min": round(60 * len(done) / busy, 2),
        "valid_rate": sum(r["valid_svg"] for r in done) / len(done),
        "stream_tokens_per_sec": _percentiles(
            [r["output_tokens"] / max(r["elapsed_sec"] - r["ttft_sec"], 1e-6) for r in done]
        ),
        "queue_sec": _percentiles([r["queue_sec"] for r in done]),
        # What a visitor waits, from pressing Generate: queue, image download, and the model.
        "visitor_first_token_sec": _percentiles([r["queue_sec"] + r["ttft_sec"] for r in done]),
        "visitor_total_sec": _percentiles([r["queue_sec"] + r["elapsed_sec"] for r in done]),
        # The model server's share alone, comparable with the benchmark's TTFT.
        "server_ttft_sec": _percentiles([r["ttft_sec"] - r["prep_sec"] for r in done]),
    }


def _spread(values: dict[str, float], scale: float = 1.0) -> str:
    return " / ".join(f"{values[p] * scale:.2f}" for p in ("p50", "p90", "p95", "p99"))


def headline_rows(
    session: dict | None = None, sweep: dict | None = None, quality: dict | None = None
) -> list[tuple[str, str, str]]:
    """(metric, result, conditions) for everything that has been measured so far."""
    rows: list[tuple[str, str, str]] = []
    if sweep:
        cold = [r for r in sweep["levels"] if r["cache"] == "cold"]
        best = max(cold, key=lambda r: r["output_tokens_per_sec"])
        how = (
            f"cold cache, {best['concurrency']} at once, {best['requests']} requests "
            f"({best['errors']} failed), up to {sweep['max_tokens']:,} tokens each"
        )
        rows += [
            ("Peak throughput", f"{best['output_tokens_per_sec']:,.0f} tokens/s", how),
            ("Time to first token, p50/p90/p95/p99", f"{_spread(best['ttft_sec'])} s", how),
            ("Time per token, p50/p90/p95/p99", f"{_spread(best['tpot_ms'])} ms", how),
            ("Total time, p50/p90/p95/p99", f"{_spread(best['e2e_sec'])} s", how),
        ]
        single = next((r for r in cold if r["concurrency"] == 1), None)
        if single:
            gain = best["output_tokens_per_sec"] / single["output_tokens_per_sec"]
            rows.append(
                ("Gain over one at a time", f"{gain:.1f}x", f"{best['concurrency']} at once vs 1")
            )
    if session and session["completed"]:
        how = (
            f"real studio use, {session['completed']} images completed, {session['failed']} failed, "
            f"{session['stopped']} stopped, up to {session['peak_parallel']} at once"
        )
        rows += [
            ("Studio throughput", f"{session['output_tokens_per_sec']:,.0f} tokens/s", how),
            ("Studio images per minute", f"{session['images_per_min']:.1f}", how),
            (
                "Drawing speed per image, median",
                f"{session['stream_tokens_per_sec']['p50']:,.0f} tokens/s",
                how,
            ),
            ("Wait for a free stream, p50/p90/p95/p99", f"{_spread(session['queue_sec'])} s", how),
            (
                "Visitor wait for first token, p50/p90/p95/p99",
                f"{_spread(session['visitor_first_token_sec'])} s",
                how,
            ),
            (
                "Visitor wait for finished SVG, p50/p90/p95/p99",
                f"{_spread(session['visitor_total_sec'])} s",
                how,
            ),
        ]
    if quality:
        run = quality["runs"][0]
        how = f"{len(run['requests'])} images, up to {run['max_tokens']:,} tokens each"
        rows += [
            ("Average time for a full drawing", f"{run['elapsed_sec']:.1f} s", how),
            ("Average tokens per drawing", f"{run['output_tokens']:,.0f}", how),
            ("Valid SVGs", f"{run['valid_rate']:.0%}", how),
            ("Edge F1 (1 is best)", f"{run['edge_f1']:.3f}", how),
            ("SSIM (blank page)", f"{run['ssim']:.3f} ({run['blank_ssim']:.3f})", how),
        ]
    return rows


def _table(head: tuple[str, ...], rows: list[tuple]) -> str:
    def cells(tag: str, values: tuple) -> str:
        return "".join(f"<{tag}>{html.escape(str(value))}</{tag}>" for value in values)

    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return f'<div class="scroll"><table><tr>{cells("th", head)}</tr>{body}</table></div>'


def write_report(
    path: Path,
    gpu: str,
    session: dict | None = None,
    sweep: dict | None = None,
    quality: dict | None = None,
    chart: Path | None = None,
) -> None:
    """Write a self-contained HTML report that can be shared as a single file."""
    parts = [
        "<h1>Vector Stream performance report</h1>",
        f"<p>{html.escape(gpu)}" + (f" · {sweep['measured_at']}" if sweep else "") + "</p>",
        _table(("Metric", "Result", "How it was measured"), headline_rows(session, sweep, quality)),
    ]
    if sweep:
        if chart:
            image = base64.b64encode(chart.read_bytes()).decode("ascii")
            parts.append(
                '<img alt="Throughput and time to first token at each number of parallel images" '
                f'src="data:image/png;base64,{image}">'
            )
        spread = "p50 / p90 / p95 / p99"
        parts += [
            "<h2>Every load level</h2>",
            "<p>Cold: every request is a new image. Warm: images the server has already seen.</p>",
            _table(
                ("Cache", "At once", "Requests", "Failed", "Tokens/s", f"First token, s ({spread})",
                 f"Per token, ms ({spread})", f"Total, s ({spread})"),
                [
                    (r["cache"], r["concurrency"], r["requests"], r["errors"],
                     f"{r['output_tokens_per_sec']:,.0f}", _spread(r["ttft_sec"]),
                     _spread(r["tpot_ms"]), _spread(r["e2e_sec"]))
                    for r in sweep["levels"]
                ],
            ),
        ]  # fmt: skip
    if quality:
        parts += [
            "<h2>Quality of each drawing</h2>",
            "<p>Edge F1 asks whether lines appear where they should (1 is best). SSIM is shown "
            "beside the score an empty white page would get.</p>",
            _table(
                ("Image", "Valid", "Edge F1", "SSIM (blank page)", "Tokens", "Seconds"),
                [
                    (Path(r["image"]).name, "yes" if r["valid_svg"] else "no", f"{r['edge_f1']:.3f}",
                     f"{r['ssim']:.3f} ({r['blank_ssim']:.3f})", f"{r['output_tokens']:,}",
                     f"{r['elapsed_sec']:.1f}")
                    for r in quality["runs"][0]["requests"]
                ],
            ),
        ]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width"><title>Vector Stream report</title>'
        "<style>body{max-width:1100px;margin:40px auto;padding:0 20px;background:#fff;"
        "color:#16181d;font:15px/1.5 system-ui,sans-serif}h1,h2{letter-spacing:-.02em}"
        "h2{margin-top:40px}p{color:#5f6470}img{width:100%;margin-top:32px}.scroll{overflow-x:auto}"
        "table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}"
        "th,td{padding:8px 12px 8px 0;border-bottom:1px solid #e6e6e1;text-align:left;"
        "vertical-align:top}th{color:#5f6470;font-weight:500}</style>" + "".join(parts) + "</html>",
        encoding="utf-8",
    )


def plot_sweep(sweep: dict, gpu: str, path: Path) -> None:
    """Save a chart of throughput and first-token latency against concurrency."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    ink, muted, grid = "#16181D", "#5F6470", "#E6E6E1"
    series = {"cold": ("New images", "#2563EB"), "warm": ("Repeated images (cached)", "#E8501A")}
    panels = (
        ("Throughput", "tokens per second", lambda r: r["output_tokens_per_sec"]),
        ("Time to first token", "seconds, 90th percentile", lambda r: r["ttft_sec"]["p90"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), facecolor="white")
    levels = sorted({r["concurrency"] for r in sweep["levels"]})
    for ax, (title, unit, value) in zip(axes, panels, strict=True):
        for cache, (label, color) in series.items():
            rows = [r for r in sweep["levels"] if r["cache"] == cache]
            xs = [levels.index(r["concurrency"]) for r in rows]
            ys = [value(r) for r in rows]
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8, label=label,
                    markeredgecolor="white", markeredgewidth=2)  # fmt: skip
        ax.set_title(f"{title}\n", loc="left", color=ink, fontsize=15, fontweight="bold")
        ax.text(0, 1.03, unit, transform=ax.transAxes, color=muted, fontsize=11)
        ax.set_xticks(range(len(levels)), [str(level) for level in levels])
        ax.set_xlabel("Images at once", color=muted)
        ax.set_ylim(0, 1.08 * max(value(r) for r in sweep["levels"]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}" if v >= 10 or v == 0 else f"{v:g}")
        ax.grid(axis="y", color=grid, linewidth=1)
        ax.tick_params(colors=muted, length=0)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 1.0), ncols=2,
               frameon=False, labelcolor=ink, fontsize=12)  # fmt: skip
    requests = sweep["levels"][0]["requests"]
    fig.text(
        0.05, 0.015, f"{gpu} · {requests} requests per point · up to {sweep['max_tokens']:,} tokens each",
        color=muted, fontsize=10,
    )  # fmt: skip
    fig.tight_layout(rect=(0.02, 0.05, 1, 0.93), w_pad=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
