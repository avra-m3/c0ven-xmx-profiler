"""Discover only trusted in-tree kernel families, never scripts from a run directory."""

from importlib import import_module
from pathlib import Path

from profiler import kernels
from profiler.adapter import register

ADAPTERS = register(
    adapter
    for path in sorted(Path(kernels.__file__).parent.glob("*_family.py"))
    for adapter in import_module(f"profiler.kernels.{path.stem}").ADAPTERS
)
KERNELS = {name: adapter.kernel for name, adapter in ADAPTERS.items()}
