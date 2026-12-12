"""Pure-stdlib HTML and SVG code view formatters for VectorStream Studio."""

from __future__ import annotations

import html

_STATUS_CLASSES = {
    "idle": "vs-idle",
    "live": "vs-live",
    "done": "vs-done",
    "warn": "vs-warn",
    "err": "vs-err",
}

_BG_CLASSES = {
    "White": "vs-bg-white",
    "Checkerboard": "vs-bg-checker",
    "Dark": "vs-bg-dark",
}


def render_header_html(model_name: str, max_concurrency: int) -> str:
    """Render the studio header bar with active model and concurrency badge."""
    return f"""
    <div class="vs-header">
      <div>
        <div class="vs-title-row">
          <h1 class="vs-title">VectorStream Studio</h1>
          <span class="vs-badge">{html.escape(model_name)} · up to {max_concurrency} streams</span>
        </div>
        <p class="vs-sub">
          Submit image URLs, batch uploads, or a clipboard snapshot to stream live vector graphics in parallel via vLLM continuous batching and PagedAttention.
        </p>
      </div>
    </div>
    """


def render_metrics_html(
    status: str = "Ready",
    status_kind: str = "idle",
    agg_tps: float = 0.0,
    avg_decode_tps: float = 0.0,
    out_tokens: int = 0,
    in_tokens: int = 0,
    avg_ttft: float | None = None,
    elapsed: float = 0.0,
    total_elems: int = 0,
    done_count: int = 0,
    batch_size: int = 0,
    active_jobs: int = 0,
    max_concurrency: int = 32,
) -> str:
    """Render the five-card telemetry bar."""
    badge_cls = _STATUS_CLASSES.get(status_kind, "vs-idle")
    ttft_str = f"{avg_ttft:.2f}s" if avg_ttft is not None else "—"
    batch_sub = (
        f"Batch {done_count}/{batch_size} done · GPU jobs {active_jobs}/{max_concurrency}"
        if batch_size > 0
        else f"GPU jobs {active_jobs} / {max_concurrency}"
    )
    canvas_noun = "canvas" if batch_size == 1 else "canvases"

    return f"""
    <div class="vs-metrics-grid">
      <div class="vs-metric-card">
        <div class="vs-metric-label">Status</div>
        <div class="vs-metric-val"><span class="vs-status-pill {badge_cls}">{html.escape(status)}</span></div>
        <div class="vs-metric-sub">{html.escape(batch_sub)}</div>
      </div>
      <div class="vs-metric-card">
        <div class="vs-metric-label">Aggregate throughput</div>
        <div class="vs-metric-val">{agg_tps:.1f} <span class="vs-unit">tok/s</span></div>
        <div class="vs-metric-sub">Avg stream: {avg_decode_tps:.1f} tok/s</div>
      </div>
      <div class="vs-metric-card">
        <div class="vs-metric-label">Tokens served</div>
        <div class="vs-metric-val">{out_tokens:,} <span class="vs-unit">out</span></div>
        <div class="vs-metric-sub">Prompt: {in_tokens:,} in</div>
      </div>
      <div class="vs-metric-card">
        <div class="vs-metric-label">Wall time</div>
        <div class="vs-metric-val">{elapsed:.1f}<span class="vs-unit">s</span></div>
        <div class="vs-metric-sub">Avg TTFT: {ttft_str}</div>
      </div>
      <div class="vs-metric-card">
        <div class="vs-metric-label">Live shapes</div>
        <div class="vs-metric-val">{total_elems:,}</div>
        <div class="vs-metric-sub">{batch_size} SVG {canvas_noun}</div>
      </div>
    </div>
    """


def render_svg_gallery(
    slots: list[dict],
    bg_mode: str = "White",
    empty_msg: str = (
        "Add image URLs, upload files, or paste a snapshot, then run parallel SVG generation."
    ),
) -> str:
    """Render single or multi-card live SVG preview stages."""
    bg_class = _BG_CLASSES.get(bg_mode, "vs-bg-white")
    if not slots:
        return f"""
        <div class="vs-stage {bg_class}">
          <div class="vs-stage-empty">{html.escape(empty_msg)}</div>
        </div>
        """

    single_mode = len(slots) == 1
    grid_cls = "vs-grid vs-grid-single" if single_mode else "vs-grid vs-grid-multi"
    cards: list[str] = []

    for s in slots:
        streaming = not s["is_done"] and s["status_kind"] == "live"
        live_cls = "vs-card-live" if streaming else ""
        pill_cls = _STATUS_CLASSES.get(s["status_kind"], "vs-idle")
        dot = '<span class="vs-pulse-dot"></span>' if streaming else ""
        layer_txt = f" · Layer {html.escape(s['layer'])}" if s.get("layer") else ""
        ttft_txt = f" · TTFT {s['ttft']:.2f}s" if s.get("ttft") is not None else ""
        stats_line = (
            f"{s['decode_tps']:.1f} tok/s · {s['out_tokens']:,} tok · "
            f"{s['elem_count']:,} shapes · {s['elapsed']:.1f}s{ttft_txt}{layer_txt}"
        )

        if s.get("live_svg"):
            body_html = f'<div class="vs-svg-inner">{s["live_svg"]}</div>'
        else:
            placeholder = s.get("error") or (
                f"{s['status']}..." if streaming else "Waiting to start..."
            )
            body_html = f'<div class="vs-stage-empty">{html.escape(placeholder)}</div>'

        card_stage_cls = "vs-card-stage-single" if single_mode else "vs-card-stage-multi"
        title_tip = s.get("source_desc") or s["filename"]
        cards.append(
            f"""
            <div class="vs-card {live_cls}">
              <div class="vs-card-head">
                <div class="vs-card-title" title="{html.escape(title_tip)}">
                  <span class="vs-idx">#{s['idx'] + 1}</span>
                  {html.escape(s['filename'])}
                </div>
                <span class="vs-status-pill {pill_cls}">{dot}{html.escape(s['status'])}</span>
              </div>
              <div class="vs-card-stats">{stats_line}</div>
              <div class="vs-card-stage {card_stage_cls} {bg_class}">
                {body_html}
              </div>
            </div>
            """
        )

    return f'<div class="{grid_cls}">{"".join(cards)}</div>'


def format_code_view(
    slots: list[dict],
    selected: str = "All SVGs (combined)",
    streaming: bool = False,
) -> str:
    """Format streamed or final SVG source markup for the code inspector."""
    if not slots:
        return ""

    def _slot_body(s: dict) -> str:
        return (
            s.get("clean_svg")
            or s.get("raw_text")
            or (f"<!-- Error: {s['error']} -->" if s.get("error") else "")
        )

    if len(slots) == 1:
        return _slot_body(slots[0])

    if selected and selected != "All SVGs (combined)":
        for s in slots:
            if selected == f"#{s['idx'] + 1} · {s['filename']}":
                return _slot_body(s)

    parts: list[str] = []
    per_slot_cap = 3500 if (streaming and len(slots) >= 4) else None
    for s in slots:
        header = (
            f"<!-- === [#{s['idx'] + 1}/{len(slots)}] {s['filename']} | "
            f"{s['status']} | {s['out_tokens']:,} tok | {s['decode_tps']:.1f} tok/s === -->"
        )
        content = _slot_body(s)
        if per_slot_cap and len(content) > per_slot_cap:
            content = (
                content[:1200]
                + "\n<!-- ... live streaming (select individual image or wait for completion for full code) ... -->\n"
                + content[-1800:]
            )
        parts.append(f"{header}\n{content}")
    return "\n\n".join(parts)
