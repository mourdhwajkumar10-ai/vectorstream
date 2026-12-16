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
      <h1 class="vs-brand">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#16181D" stroke-width="2"
          stroke-linecap="round" aria-hidden="true"><path d="M3 18 C8 4 16 20 21 6"/><circle cx="21"
          cy="6" r="2" fill="#FF5A1F" stroke="none"/></svg>
        Vector Stream
      </h1>
      <span class="vs-badge">{html.escape(model_name)} · up to {max_concurrency} streams</span>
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
    """Render the status line and headline numbers."""
    badge_cls = _STATUS_CLASSES.get(status_kind, "vs-idle")
    ttft_str = f"{avg_ttft:.2f}s" if avg_ttft is not None else "—"
    jobs = f"{active_jobs} of {max_concurrency} streams in use by everyone"
    batch_sub = f"Batch {done_count}/{batch_size} · {jobs}" if batch_size > 0 else jobs
    canvas_noun = "canvas" if batch_size == 1 else "canvases"
    stats = (
        ("Throughput", f"{agg_tps:,.0f}", "tok/s", f"{avg_decode_tps:.1f} per stream"),
        ("Tokens out", f"{out_tokens:,}", "", f"{in_tokens:,} prompt in"),
        ("Wall time", f"{elapsed:.1f}", "s", f"First token {ttft_str} avg"),
        ("Live shapes", f"{total_elems:,}", "", f"{batch_size} SVG {canvas_noun}"),
    )
    cells = "".join(
        f"""
      <div>
        <div class="vs-metric-label">{label}</div>
        <div class="vs-metric-val">{value}<span class="vs-unit">{unit}</span></div>
        <div class="vs-metric-sub">{sub}</div>
      </div>"""
        for label, value, unit, sub in stats
    )
    return f"""
    <div class="vs-metrics-grid">
      <div class="vs-status-line">
        <span class="vs-status-pill {badge_cls}"><span class="vs-dot"></span>{html.escape(status)}</span>
        <span>{batch_sub}</span>
      </div>{cells}
    </div>
    """


def _group(slot: dict) -> str:
    """Which filter a slot belongs to."""
    if slot["status_kind"] == "live":
        return "drawing"
    if slot["status_kind"] == "idle":
        return "queued"
    return "failed" if slot["status_kind"] == "err" or slot["status"] == "Stopped" else "done"


def render_svg_gallery(
    slots: list[dict],
    bg_mode: str = "White",
    empty_msg: str = "Add image URLs or files, then press Generate to watch them being drawn.",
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
    stage_cls = "vs-card-stage-single" if single_mode else "vs-card-stage-multi"
    cards: list[str] = []
    groups = [_group(s) for s in slots]

    for s, group in zip(slots, groups, strict=True):
        pill_cls = _STATUS_CLASSES.get(s["status_kind"], "vs-idle")
        stats_line = f"{s['elem_count']:,} shapes · {s['decode_tps']:.0f} tok/s · {s['elapsed']:.1f}s"
        if s.get("live_svg"):
            body_html = f'<div class="vs-svg-inner">{s["live_svg"]}</div>'
        else:
            placeholder = s.get("error") or (
                "Waiting for a free stream" if group == "queued" else s["status"]
            )
            body_html = f'<div class="vs-stage-empty">{html.escape(placeholder)}</div>'

        title_tip = s.get("source_desc") or s["filename"]
        cards.append(
            f"""
            <article class="vs-card" data-group="{group}">
              <div class="vs-card-stage {stage_cls} {bg_class}">
                {body_html}
                <span class="vs-bar vs-bar-{group}"></span>
              </div>
              <div class="vs-card-foot">
                <div class="vs-card-text">
                  <div class="vs-card-title" title="{html.escape(title_tip)}">#{s["idx"] + 1} {html.escape(s["filename"])}</div>
                  <div class="vs-card-stats">{stats_line}</div>
                </div>
                <span class="vs-status-pill {pill_cls}"><span class="vs-dot"></span>{html.escape(s["status"])}</span>
              </div>
            </article>
            """
        )

    counts = [(name, groups.count(name)) for name in ("done", "drawing", "queued", "failed")]
    strip = "".join(
        f'<span class="vs-strip-{name}" style="flex:{count}"></span>' for name, count in counts if count
    )
    legend = "".join(f"<span>{name.capitalize()} <b>{count}</b></span>" for name, count in counts)
    return (
        f'<div class="vs-strip">{strip}</div><div class="vs-counts">{legend}</div>'
        f'<div class="{grid_cls}">{"".join(cards)}</div>'
    )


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
