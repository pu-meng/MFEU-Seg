"""SwiftFuse: Skin Lesion Segmentation Network."""

import importlib.util
import sys
import types

# Lightweight package stub for mamba_ssm if transformers' optional generation helper is absent.
if "mamba_ssm" not in sys.modules:
    spec = importlib.util.find_spec("mamba_ssm")
    if spec is not None and spec.submodule_search_locations:
        pkg = types.ModuleType("mamba_ssm")
        pkg.__path__ = list(spec.submodule_search_locations)
        pkg.__file__ = spec.origin
        sys.modules["mamba_ssm"] = pkg

from .losses import BCEDiceLoss
from .model import SwiftFuse, build_swiftfuse

__all__ = ["SwiftFuse", "BCEDiceLoss", "build_swiftfuse"]
