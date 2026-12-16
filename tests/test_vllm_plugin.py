"""The vLLM plugin, against stand-ins that mirror how vLLM v0.33.0 uses these settings."""

from __future__ import annotations

import os
import sys
import tomllib
import types
import unittest
from importlib.metadata import EntryPoint
from pathlib import Path
from unittest import mock

from vectorstream import vllm_plugin

# vLLM freezes the constants into defaults and copies them into the model module by value.
PROCESSOR_SOURCE = """
BASE_SIZE = 1024
IMAGE_SIZE = 640
CROP_MODE = True
MAX_CROPS = 6

class DeepseekOCRProcessor:
    def __init__(self, tokenizer=None, image_size: int = IMAGE_SIZE, base_size: int = BASE_SIZE,
                 strategy: str = "v1", max_crops: int = MAX_CROPS):
        self.settings = (image_size, base_size, strategy, max_crops)

    def process_one(self, prompt, images, crop_mode: bool = CROP_MODE):
        return crop_mode

    def __call__(self, *, prompt, images, crop_mode: bool = CROP_MODE):
        return crop_mode
"""
MODEL_SOURCE = f"""
from {vllm_plugin.PROCESSOR_MODULE} import BASE_SIZE, CROP_MODE, IMAGE_SIZE

def token_grid():
    return BASE_SIZE // 16, IMAGE_SIZE // 16, CROP_MODE
"""


class VllmPluginTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(sys.modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def install_fake_vllm(self, processor_source: str = PROCESSOR_SOURCE) -> None:
        for name, source in (
            (vllm_plugin.PROCESSOR_MODULE, processor_source),
            (vllm_plugin.MODEL_MODULE, MODEL_SOURCE),
        ):
            parts = name.split(".")
            for i in range(1, len(parts)):
                sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(parts[i - 1]))
            module = types.ModuleType(name)
            sys.modules[name] = module
            exec(source, module.__dict__)

    def register(self, enabled: str = "1") -> None:
        with mock.patch.dict(os.environ, {vllm_plugin.ENABLE_VAR: enabled}):
            vllm_plugin.register()

    def observed(self) -> tuple:
        processor = sys.modules[vllm_plugin.PROCESSOR_MODULE].DeepseekOCRProcessor()
        return (
            processor.settings,
            processor.process_one("", []),
            processor(prompt="", images=[]),
            sys.modules[vllm_plugin.MODEL_MODULE].token_grid(),
        )

    def test_every_use_of_the_settings_changes(self) -> None:
        self.install_fake_vllm()
        self.register()
        expected = ((2048, 2048, "v1", 6), False, False, (128, 128, False))
        self.assertEqual(self.observed(), expected)
        self.register()  # vLLM may call plugins more than once per process
        self.assertEqual(self.observed(), expected)

    def test_does_nothing_unless_enabled(self) -> None:
        self.install_fake_vllm()
        before = self.observed()
        self.register(enabled="")
        self.assertEqual(self.observed(), before)

    def test_incompatible_vllm_fails_loudly_and_changes_nothing(self) -> None:
        self.install_fake_vllm(PROCESSOR_SOURCE.replace("crop_mode: bool = CROP_MODE", "**kw"))
        with self.assertRaisesRegex(RuntimeError, "crop_mode"):
            self.register()
        self.assertEqual(sys.modules[vllm_plugin.PROCESSOR_MODULE].BASE_SIZE, 1024)

    def test_entry_point_resolves_to_the_plugin(self) -> None:
        pyproject = Path(__file__).parents[1] / "pyproject.toml"
        config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        ((name, value),) = config["project"]["entry-points"]["vllm.general_plugins"].items()
        loaded = EntryPoint(name, value, "vllm.general_plugins").load()
        self.assertIs(loaded, vllm_plugin.register)


if __name__ == "__main__":
    unittest.main()
