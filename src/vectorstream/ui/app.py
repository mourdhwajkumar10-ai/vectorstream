"""Gradio 6 web studio and CLI entrypoint for VectorStream."""

from __future__ import annotations

import argparse
from pathlib import Path

from vectorstream.config import Settings
from vectorstream.engine import InferenceEngine
from vectorstream.imaging import collect_image_sources
from vectorstream.ui.templates import (
    format_code_view,
    render_header_html,
    render_metrics_html,
    render_svg_gallery,
)

PRESET_TEMPS: dict[str, float] = {
    "CAD, invoices, diagrams": 0.0,
    "Logos and illustration": 0.2,
    "Photos and scenes": 0.6,
}

# The design has no dark variant. Gradio adds the class on load and when the system theme changes.
_FORCE_LIGHT_JS = """() => {
    const lighten = () => document.body.classList.contains('dark')
        && document.body.classList.remove('dark');
    new MutationObserver(lighten).observe(document.body, { attributeFilter: ['class'] });
    lighten();
}"""
_FILTER_JS = """(choice) => {
    document.querySelector('.vs-main').dataset.vsFilter = choice;
    return choice;
}"""

_STYLES_PATH = Path(__file__).with_name("styles.css")


def load_styles() -> str:
    return _STYLES_PATH.read_text(encoding="utf-8")


def build_demo(settings: Settings | None = None):
    """Build and configure the VectorStream Gradio Blocks application."""
    import gradio as gr

    cfg = settings or Settings.from_env()
    engine = InferenceEngine(cfg)

    async def generate_live_svgs(
        urls_text: str | None,
        multi_files: list | None,
        single_image: str | None,
        temperature: float,
        max_tokens: int,
        bg_mode: str,
    ):
        sources = collect_image_sources(urls_text, multi_files, single_image)
        if not sources:
            yield (
                render_metrics_html(
                    status="Add image URLs or upload files first",
                    status_kind="warn",
                    active_jobs=engine.active_requests,
                    max_concurrency=cfg.max_concurrency,
                ),
                render_svg_gallery([], bg_mode=bg_mode),
                "",
                gr.update(choices=["All SVGs (combined)"], value="All SVGs (combined)"),
                None,
                [],
            )
            return

        code_choices = (
            [f"#1 · {sources[0].label}"]
            if len(sources) == 1
            else ["All SVGs (combined)"]
            + [f"#{i + 1} · {src.label}" for i, src in enumerate(sources)]
        )
        default_choice = code_choices[0]

        async for snap in engine.stream_batch(sources, temperature, max_tokens):
            yield (
                render_metrics_html(
                    status=snap.status,
                    status_kind=snap.status_kind,
                    agg_tps=snap.agg_tps,
                    avg_decode_tps=snap.avg_decode_tps,
                    out_tokens=snap.out_tokens,
                    in_tokens=snap.in_tokens,
                    avg_ttft=snap.avg_ttft,
                    elapsed=snap.elapsed,
                    total_elems=snap.total_elems,
                    done_count=snap.done_count,
                    batch_size=snap.batch_size,
                    active_jobs=snap.active_jobs,
                    max_concurrency=cfg.max_concurrency,
                ),
                render_svg_gallery(snap.slots, bg_mode=bg_mode),
                format_code_view(snap.slots, default_choice, streaming=not snap.is_final),
                gr.update(choices=code_choices, value=default_choice),
                snap.download_files,
                snap.slots,
            )

    def update_bg(batch_snap: list[dict], bg_mode: str) -> str:
        return render_svg_gallery(batch_snap or [], bg_mode=bg_mode)

    def update_code_selection(batch_snap: list[dict], selected: str) -> str:
        return format_code_view(batch_snap or [], selected, streaming=False)

    def apply_preset(preset_label: str) -> float:
        return PRESET_TEMPS.get(preset_label, 0.0)

    def clear_inputs():
        return (
            "",
            None,
            None,
            render_metrics_html(
                active_jobs=engine.active_requests,
                max_concurrency=cfg.max_concurrency,
            ),
            render_svg_gallery([]),
            "",
            gr.update(choices=["All SVGs (combined)"], value="All SVGs (combined)"),
            None,
            [],
        )

    with gr.Blocks(title="Vector Stream") as demo:
        batch_state = gr.State([])
        gr.HTML(render_header_html(cfg.model_name, cfg.max_concurrency))

        with gr.Row():
            with gr.Column(scale=1, min_width=300, elem_classes="vs-side"):
                gr.Markdown("## Sources", elem_classes="vs-heading")
                with gr.Tabs():
                    with gr.Tab("URLs"):
                        urls_in = gr.Textbox(
                            show_label=False,
                            placeholder="Paste image URLs, one per line",
                            lines=5,
                            max_lines=14,
                        )
                    with gr.Tab("Upload"):
                        multi_files_in = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            type="filepath",
                            show_label=False,
                            height=200,
                        )
                    with gr.Tab("Paste / Camera"):
                        single_img_in = gr.Image(
                            type="filepath",
                            sources=["clipboard", "upload", "webcam"],
                            show_label=False,
                            height=230,
                        )

                preset = gr.Radio(
                    choices=list(PRESET_TEMPS.keys()),
                    value="CAD, invoices, diagrams",
                    label="What are you tracing?",
                    elem_classes="vs-presets",
                )
                temp_slider = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.05, value=0.0, label="Temperature"
                )
                max_tokens_slider = gr.Slider(
                    minimum=1024, maximum=30000, step=512, value=30000, label="Max tokens"
                )

                generate_btn = gr.Button(
                    "Generate SVGs", variant="primary", elem_classes="vs-btn vs-btn-main"
                )
                with gr.Row():
                    stop_btn = gr.Button("Stop", min_width=80, elem_classes="vs-btn")
                    clear_btn = gr.Button("Clear", min_width=80, elem_classes="vs-btn")

                bg_radio = gr.Radio(
                    choices=["White", "Checkerboard", "Dark"],
                    value="White",
                    label="Canvas background",
                    elem_classes="vs-filter",
                )
                download_files = gr.File(
                    file_count="multiple", label="Download SVGs", interactive=False
                )

            with gr.Column(scale=3, min_width=320, elem_classes="vs-main"):
                metrics_out = gr.HTML(
                    value=render_metrics_html(max_concurrency=cfg.max_concurrency)
                )
                show_radio = gr.Radio(
                    choices=["All", "Drawing", "Done", "Queued", "Failed"],
                    value="All",
                    show_label=False,
                    container=False,
                    elem_classes="vs-filter",
                )
                svg_gallery = gr.HTML(value=render_svg_gallery([]))
                with gr.Accordion("SVG source", open=False):
                    code_selector = gr.Dropdown(
                        choices=["All SVGs (combined)"],
                        value="All SVGs (combined)",
                        label="Image",
                        interactive=True,
                    )
                    live_code = gr.Code(
                        language="html",
                        show_label=False,
                        lines=14,
                        max_lines=22,
                        interactive=False,
                        buttons=["copy", "download"],
                    )

        # Runs in the browser, so it keeps working while the gallery is being streamed.
        show_radio.change(fn=None, js=_FILTER_JS, inputs=[show_radio], outputs=[show_radio])
        preset.change(fn=apply_preset, inputs=[preset], outputs=[temp_slider], queue=False)
        bg_radio.change(
            fn=update_bg, inputs=[batch_state, bg_radio], outputs=[svg_gallery], queue=False
        )
        code_selector.change(
            fn=update_code_selection,
            inputs=[batch_state, code_selector],
            outputs=[live_code],
            queue=False,
        )

        gen_event = generate_btn.click(
            fn=generate_live_svgs,
            inputs=[
                urls_in,
                multi_files_in,
                single_img_in,
                temp_slider,
                max_tokens_slider,
                bg_radio,
            ],
            outputs=[
                metrics_out,
                svg_gallery,
                live_code,
                code_selector,
                download_files,
                batch_state,
            ],
            concurrency_limit=cfg.max_concurrency,
        )
        stop_btn.click(fn=None, cancels=[gen_event], queue=False)
        clear_btn.click(
            fn=clear_inputs,
            inputs=[],
            outputs=[
                urls_in,
                multi_files_in,
                single_img_in,
                metrics_out,
                svg_gallery,
                live_code,
                code_selector,
                download_files,
                batch_state,
            ],
            queue=False,
        )

    demo.queue(default_concurrency_limit=cfg.max_concurrency, max_size=64)
    return demo


def launch_app(
    settings: Settings | None = None,
    prevent_thread_lock: bool = False,
):
    """Launch the VectorStream Gradio studio server."""
    import gradio as gr

    cfg = settings or Settings.from_env()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    demo = build_demo(cfg)
    app, local_url, share_url = demo.launch(
        share=cfg.share,
        server_name=cfg.host,
        server_port=cfg.port,
        inline=False,
        prevent_thread_lock=prevent_thread_lock,
        theme=gr.themes.Base(
            font=[gr.themes.GoogleFont("Geist"), "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "monospace"],
        ).set(
            body_background_fill="#F6F6F3",
            body_background_fill_dark="#F6F6F3",
            color_accent="#16181D",
            slider_color="#16181D",
        ),
        css=load_styles(),
        js=_FORCE_LIGHT_JS,
        allowed_paths=[str(cfg.output_dir)],
    )
    print(f"Local URL:  {local_url}")
    if share_url:
        print(f"Public URL: {share_url}")
    return demo, local_url, share_url


def main(argv: list[str] | None = None) -> None:
    base = Settings.from_env()
    parser = argparse.ArgumentParser(
        prog="vectorstream-studio",
        description="Launch the VectorStream Gradio studio for parallel Image-to-SVG generation.",
    )
    parser.add_argument("--host", default=base.host, help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=base.port, help="Bind port (default: 7860).")
    parser.add_argument(
        "--share",
        action="store_true",
        default=base.share,
        help="Create a public Gradio share tunnel.",
    )
    parser.add_argument(
        "--vllm-url",
        default=base.vllm_base_url,
        help="vLLM OpenAI-compatible API base URL.",
    )
    parser.add_argument("--model", default=base.model_name, help="Served model name.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base.output_dir,
        help="Directory to store generated SVGs and batch ZIPs.",
    )
    args = parser.parse_args(argv)

    cfg = Settings(
        vllm_base_url=args.vllm_url,
        api_key=base.api_key,
        model_name=args.model,
        output_dir=args.output_dir,
        max_concurrency=base.max_concurrency,
        max_image_mb=base.max_image_mb,
        port=args.port,
        host=args.host,
        share=args.share,
    )
    launch_app(cfg, prevent_thread_lock=False)


if __name__ == "__main__":
    main()
