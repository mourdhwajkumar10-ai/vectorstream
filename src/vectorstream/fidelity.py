"""Scores how closely generated SVGs match their source images.

Takes reports from `vectorstream-bench`. Passing several, each run with a different
`--max-tokens`, shows which token budgets are worth their cost.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from vectorstream.imaging import pad_to_2048

_SIZE = 1024
_SSIM_WINDOW = 8
_EDGE_THRESHOLD = 32.0
_EDGE_TOLERANCE_PX = 3

_BROWSERS = (
    "google-chrome",
    "chromium",
    "chromium-browser",
    "chrome",
    "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)


def find_browser() -> str:
    """Locate a Chromium-based browser, the same kind of renderer the studio's users have."""
    override = os.environ.get("VECTORSTREAM_BROWSER")
    for candidate in [override] if override else _BROWSERS:
        if path := shutil.which(candidate):
            return path
    raise RuntimeError("No Chrome, Chromium, or Edge found. Set VECTORSTREAM_BROWSER to its path.")


def render_svg(svg: str, size: int, browser: str) -> Image.Image:
    """Rasterize an SVG to a square image, with scripts and network access disabled."""
    page = (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:\">"
        "<style>body{margin:0;background:#fff}"
        f"body>svg{{display:block;width:{size}px;height:{size}px}}</style>{svg}"
    )
    # Deleting can race with the browser's helper processes releasing the profile on Windows.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        html, png = Path(tmp, "page.html"), Path(tmp, "page.png")
        html.write_text(page, encoding="utf-8")
        # Chrome won't start as root with its sandbox on, and containers usually run as root.
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        result = subprocess.run(
            [
                browser,
                *(["--no-sandbox", "--disable-dev-shm-usage"] if is_root else []),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                # Headless Chrome reserves part of the window for its toolbar, so leave room.
                f"--window-size={max(size, 600)},{size + 200}",
                f"--user-data-dir={Path(tmp, 'profile')}",
                f"--screenshot={png}",
                html.as_uri(),
            ],
            capture_output=True,
            timeout=120,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"{browser} exited with {result.returncode}: {stderr}")
        with Image.open(png) as image:
            return image.convert("RGB").crop((0, 0, size, size))


def _gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float64)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean structural similarity of two grayscale arrays, over uniform 8x8 windows."""

    def window_mean(x: np.ndarray) -> np.ndarray:
        n = _SSIM_WINDOW
        total = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n]) / n**2

    mean_a, mean_b = window_mean(a), window_mean(b)
    var_a = window_mean(a * a) - mean_a**2
    var_b = window_mean(b * b) - mean_b**2
    cov = window_mean(a * b) - mean_a * mean_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * mean_a * mean_b + c1) * (2 * cov + c2)) / (
        (mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2)
    )
    return float(score.mean())


def edge_f1(reference: Image.Image, output: Image.Image) -> float:
    """How well edges coincide, within a few pixels, penalizing missing and invented ones."""

    def edges(image: Image.Image) -> np.ndarray:
        dy, dx = np.gradient(_gray(image))
        return np.hypot(dx, dy) > _EDGE_THRESHOLD

    def near(mask: np.ndarray) -> np.ndarray:
        grown = Image.fromarray(mask.astype(np.uint8) * 255)
        return np.asarray(grown.filter(ImageFilter.MaxFilter(2 * _EDGE_TOLERANCE_PX + 1))) > 0

    ref, out = edges(reference), edges(output)
    if not ref.any() or not out.any():
        return float(ref.any() == out.any())
    precision = (out & near(ref)).sum() / out.sum()
    recall = (ref & near(out)).sum() / ref.sum()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def compare(reference: Image.Image, output: Image.Image) -> dict[str, float]:
    """Score two images of the same size. `blank_ssim` is what an empty white page would get."""
    blank = Image.new("RGB", reference.size, "white")
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(output, dtype=np.float64)
    return {
        "ssim": ssim(_gray(reference), _gray(output)),
        "blank_ssim": ssim(_gray(reference), _gray(blank)),
        "edge_f1": edge_f1(reference, output),
        "mae": float(np.abs(difference).mean() / 255),
    }


def content_box(image_size: tuple[int, int], canvas: int) -> tuple[int, int, int, int]:
    """Where an image lands on the padded square canvas."""
    scale = canvas / max(image_size)
    width, height = (round(side * scale) for side in image_size)
    left, top = (canvas - width) // 2, (canvas - height) // 2
    return left, top, left + width, top + height


def score_svg(image_path: str, svg_path: str | None, browser: str) -> dict[str, float]:
    """Compare an SVG with the padded canvas the model was shown, ignoring the padding."""
    with Image.open(image_path) as source:
        box = content_box(ImageOps.exif_transpose(source).size, _SIZE)
        reference = pad_to_2048(source).resize((_SIZE, _SIZE), Image.Resampling.LANCZOS).crop(box)
    if svg_path is None:
        # No output earns nothing, so failures can't raise a run's average by being skipped.
        blank = compare(reference, Image.new("RGB", reference.size, "white"))
        return {**blank, "ssim": 0.0, "edge_f1": 0.0, "mae": 1.0}
    svg = Path(svg_path).read_text(encoding="utf-8")
    return compare(reference, render_svg(svg, _SIZE, browser).crop(box))


def pareto_front(runs: list[dict]) -> list[bool]:
    """Mark runs that no other run beats on quality, tokens, and latency together."""

    def cost(run: dict) -> tuple[float, float, float]:
        return -run["edge_f1"], run["output_tokens"], run["elapsed_sec"]

    def dominates(a: tuple, b: tuple) -> bool:
        return a != b and all(x <= y for x, y in zip(a, b, strict=True))

    costs = [cost(run) for run in runs]
    return [not any(dominates(other, mine) for other in costs) for mine in costs]


def evaluate_reports(report_paths: list[Path], browser: str) -> dict:
    """Score every request in each benchmark report and average per report."""
    runs = []
    for path in report_paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if "requests" not in report:
            raise ValueError(f"{path} has no saved SVGs to score. Was it made with --sweep?")
        scored = [
            {**request, **score_svg(request["image"], request["svg_path"], browser)}
            for request in report["requests"]
        ]
        averaged = ("edge_f1", "ssim", "blank_ssim", "mae", "output_tokens", "elapsed_sec")
        runs.append(
            {
                "report": path.name,
                "max_tokens": report["max_tokens"],
                "valid_rate": float(np.mean([request["valid_svg"] for request in scored])),
                **{key: float(np.mean([request[key] for request in scored])) for key in averaged},
                "requests": scored,
            }
        )
    for run, optimal in zip(runs, pareto_front(runs), strict=True):
        run["pareto_optimal"] = optimal
    return {"runs": runs}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vectorstream-eval",
        description="Score generated SVGs against their source images.",
    )
    parser.add_argument("reports", nargs="+", type=Path, help="Reports from vectorstream-bench.")
    parser.add_argument("--output", type=Path, default=Path("outputs/fidelity.json"))
    args = parser.parse_args(argv)

    result = evaluate_reports(args.reports, find_browser())
    print(
        f"{'Max tok':>8} {'Edge F1':>8} {'SSIM':>6} {'(blank)':>8} {'Valid':>6} "
        f"{'Tokens':>8} {'Sec':>7}  Pareto"
    )
    for run in result["runs"]:
        print(
            f"{run['max_tokens']:>8} {run['edge_f1']:>8.3f} {run['ssim']:>6.3f} "
            f"{run['blank_ssim']:>8.3f} {run['valid_rate']:>6.0%} {run['output_tokens']:>8.0f} "
            f"{run['elapsed_sec']:>7.1f}  {'yes' if run['pareto_optimal'] else 'no'}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved per-image scores to {args.output}")


if __name__ == "__main__":
    main()
