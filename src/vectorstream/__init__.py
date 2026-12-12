"""VectorStream: Real-time parallel Image-to-SVG serving engine and studio."""

from vectorstream.config import Settings
from vectorstream.engine import BatchSnapshot, InferenceEngine, SlotState
from vectorstream.svg_stream import build_live_svg, extract_clean_final_svg

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BatchSnapshot",
    "InferenceEngine",
    "Settings",
    "SlotState",
    "build_live_svg",
    "extract_clean_final_svg",
]
