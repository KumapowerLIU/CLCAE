"""Build each original CUDA operator at first use on a CUDA tensor."""

from functools import cache
from pathlib import Path
from types import ModuleType


@cache
def extension(name: str) -> ModuleType:
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent
    stem = {"fused": "fused_bias_act", "upfirdn2d": "upfirdn2d"}[name]
    return load(name, [str(root / f"{stem}.cpp"), str(root / f"{stem}_kernel.cu")])
