"""DuoEdit: a unified local video editing model that learns only two primitive operators.

Typical use::

    from duoedit import DuoEditPipeline, build_conditioning, load_job

    pipeline = DuoEditPipeline.from_pretrained("path/to/Wan2.2-Fun-A14B-Control", "path/to/DuoEdit")
    cond = build_conditioning(load_job("path/to/job"))
    video = pipeline(cond)          # (1, 3, F, H, W) float32 in [0, 1]
"""

import importlib
from typing import Any, List

__version__ = "1.0.0"

_EXPORTS = {
    "DuoEditPipeline": "duoedit.pipeline",
    "build_conditioning": "duoedit.conditioning",
    "load_job": "duoedit.spec",
    "make_job": "duoedit.spec",
    "find_jobs": "duoedit.spec",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_EXPORTS))
