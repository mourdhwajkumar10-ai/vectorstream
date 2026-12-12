#!/usr/bin/env python3
"""Patch vLLM's DeepSeek-OCR processor to enforce 2048x2048 single global view."""

from __future__ import annotations

import argparse
import re
import sysconfig
from pathlib import Path

TARGET_SETTINGS: dict[str, int | bool] = {
    "BASE_SIZE": 2048,
    "IMAGE_SIZE": 2048,
    "CROP_MODE": False,
}

_RELATIVE_PROCESSOR_PATH = Path("vllm/transformers_utils/processors/deepseek_ocr.py")


def default_processor_path() -> Path:
    """Resolve the installed vLLM deepseek_ocr.py path inside the active environment."""
    return Path(sysconfig.get_paths()["purelib"]) / _RELATIVE_PROCESSOR_PATH


def patch_deepseek_ocr_source(source: str) -> tuple[str, int]:
    """Rewrite BASE_SIZE, IMAGE_SIZE, and CROP_MODE in deepseek_ocr.py source text."""
    updated = source
    changed_count = 0
    for name, value in TARGET_SETTINGS.items():
        pattern = re.compile(rf"(?m)^({name}\s*(?::[^=]+)?=\s*).*$")
        matches = list(pattern.finditer(updated))
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected 1 definition for {name} in deepseek_ocr.py, found {len(matches)}."
            )
        new_text = pattern.sub(rf"\g<1>{value!r}", updated)
        if new_text != updated:
            changed_count += 1
        updated = new_text
    return updated, changed_count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Patch vLLM deepseek_ocr.py for 2048x2048 single global view.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Optional explicit path to deepseek_ocr.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report planned changes without modifying the file.",
    )
    args = parser.parse_args(argv)

    target_path = args.path or default_processor_path()
    if not target_path.is_file():
        raise FileNotFoundError(f"Processor file not found: {target_path}")

    original = target_path.read_text(encoding="utf-8")
    updated, changed_count = patch_deepseek_ocr_source(original)

    if args.dry_run:
        print(f"[dry-run] {target_path}: {changed_count} setting(s) would be updated.")
        return

    if changed_count > 0:
        target_path.write_text(updated, encoding="utf-8")
        print(f"Patched {changed_count} setting(s) in {target_path}")
    else:
        print(f"Already up to date: {target_path}")


if __name__ == "__main__":
    main()
