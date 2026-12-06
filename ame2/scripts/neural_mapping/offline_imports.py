"""Import ``ame2`` without starting Isaac Sim.

Call :func:`prepare` before any ``ame2`` import. The package init loads
``omni.ext``, and a normal ``import isaaclab`` loads the Kit bootstrap rather
than the Python terrain sources.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path


def prepare() -> Path:
    if "omni" not in sys.modules:
        omni = types.ModuleType("omni")
        ext = types.ModuleType("omni.ext")

        class IExt:
            pass

        ext.IExt = IExt
        omni.ext = ext
        sys.modules["omni"] = omni
        sys.modules["omni.ext"] = ext

    for entry in list(sys.path):
        src = Path(entry) / "isaaclab" / "source" / "isaaclab"
        marker = src / "isaaclab" / "terrains" / "sub_terrain_cfg.py"
        if marker.is_file():
            text = str(src)
            if text in sys.path:
                sys.path.remove(text)
            sys.path.insert(0, text)
            return src
    raise ModuleNotFoundError(
        "Isaac Lab sources were not found on sys.path. Use the ame2-mapping interpreter."
    )
