"""Configuration settings for VectorStream."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, minimum: int = 1) -> int:
    if value is None or not value.strip():
        return default
    try:
        return max(minimum, int(value.strip()))
    except ValueError:
        return default


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration loaded from environment variables or CLI flags."""

    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    model_name: str = "Unlimited-SVG"
    output_dir: Path = Path.cwd() / "outputs" / "svgs"
    max_concurrency: int = 32
    max_image_mb: int = 25
    port: int = 7860
    host: str = "0.0.0.0"
    share: bool = False

    @property
    def max_image_bytes(self) -> int:
        return self.max_image_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        """Build a Settings instance from VECTORSTREAM_* environment variables."""
        out_raw = os.environ.get("VECTORSTREAM_OUTPUT_DIR", "").strip()
        output_dir = Path(out_raw).expanduser() if out_raw else (Path.cwd() / "outputs" / "svgs")

        return cls(
            vllm_base_url=os.environ.get("VECTORSTREAM_VLLM_URL", "http://127.0.0.1:8000/v1").strip(),
            api_key=os.environ.get("VECTORSTREAM_API_KEY", "EMPTY").strip() or "EMPTY",
            model_name=os.environ.get("VECTORSTREAM_MODEL", "Unlimited-SVG").strip() or "Unlimited-SVG",
            output_dir=output_dir,
            max_concurrency=_parse_int(os.environ.get("VECTORSTREAM_MAX_CONCURRENCY"), 32, minimum=1),
            max_image_mb=_parse_int(os.environ.get("VECTORSTREAM_MAX_IMAGE_MB"), 25, minimum=1),
            port=_parse_int(os.environ.get("VECTORSTREAM_PORT"), 7860, minimum=1),
            host=os.environ.get("VECTORSTREAM_HOST", "0.0.0.0").strip() or "0.0.0.0",
            share=_parse_bool(os.environ.get("VECTORSTREAM_SHARE"), default=False),
        )
