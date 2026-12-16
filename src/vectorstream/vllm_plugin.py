"""vLLM plugin: run DeepSeek-OCR models with a single 2048x2048 view instead of 640px tiles.

vLLM loads this through its `vllm.general_plugins` entry point in every process it starts.
The change is made in memory and only when VECTORSTREAM_VLLM_2048=1, so other DeepSeek-OCR
deployments sharing the environment are unaffected.

vLLM's own `--mm-processor-kwargs` is not enough in v0.33.0: the placeholder token count is
computed from module constants, so it would disagree with what the processor produces.
"""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Callable

ENABLE_VAR = "VECTORSTREAM_VLLM_2048"
PROCESSOR_MODULE = "vllm.transformers_utils.processors.deepseek_ocr"
MODEL_MODULE = "vllm.model_executor.models.deepseek_ocr"

_CONSTANTS = {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}


def _check_default(func: Callable, name: str) -> None:
    param = inspect.signature(func).parameters.get(name)
    if param is None or param.default is param.empty:
        raise RuntimeError(f"Unsupported vLLM version: {func.__qualname__} has no {name} default.")


def _set_default(func: Callable, name: str, value: object) -> None:
    if name in (func.__kwdefaults__ or {}):
        func.__kwdefaults__[name] = value
        return
    code = func.__code__
    positional = code.co_varnames[: code.co_argcount]
    defaults = list(func.__defaults__)
    defaults[positional.index(name) - len(positional)] = value
    func.__defaults__ = tuple(defaults)


def register() -> None:
    """Entry point called by vLLM, possibly several times per process."""
    if os.environ.get(ENABLE_VAR) != "1":
        return
    modules = [importlib.import_module(name) for name in (PROCESSOR_MODULE, MODEL_MODULE)]
    processor = modules[0].DeepseekOCRProcessor
    defaults = [
        (processor.__init__, "base_size", 2048),
        (processor.__init__, "image_size", 2048),
        (processor.process_one, "crop_mode", False),
        (processor.__call__, "crop_mode", False),
    ]

    # Check everything first so an unexpected vLLM version is never left half-configured.
    for module in modules:
        for name in _CONSTANTS:
            if not hasattr(module, name):
                raise RuntimeError(f"Unsupported vLLM version: {module.__name__} has no {name}.")
    for func, name, _ in defaults:
        _check_default(func, name)

    for module in modules:
        for name, value in _CONSTANTS.items():
            setattr(module, name, value)
    for func, name, value in defaults:
        _set_default(func, name, value)
