"""
numba-cuda - CUDA backend for Numba.
"""

from __future__ import annotations

__version__ = "0.1.0"

try:
    from . import cuda_interop
except ImportError:
    cuda_interop = None

from .cudadrv.driver import vector_add


def is_available() -> bool:
    """Return whether the compiled CUDA extension imported successfully."""
    return cuda_interop is not None


def get_version() -> str:
    """Return the package version."""
    return __version__


__all__ = ["__version__", "cuda_interop", "get_version", "is_available", "vector_add"]
