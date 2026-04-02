"""
Small Python wrapper around the compiled CUDA extension.
"""

from __future__ import annotations

from collections.abc import Iterable


def _extension():
    from .. import cuda_interop

    if cuda_interop is None:
        raise RuntimeError(
            "The numba_cuda.cuda_interop extension is not available. "
            "Build the package with a CUDA toolkit installed."
        )
    return cuda_interop


def vector_add(left: Iterable[float], right: Iterable[float]) -> list[float]:
    """Add two vectors on the GPU and return the result as a Python list."""
    lhs = [float(value) for value in left]
    rhs = [float(value) for value in right]

    if len(lhs) != len(rhs):
        raise ValueError("left and right must contain the same number of elements")

    if not lhs:
        return []

    return _extension().vector_add(lhs, rhs, len(lhs))
