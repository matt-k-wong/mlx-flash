"""
mlx_flash.kernels
========================
Optional Metal kernels for accelerated flash operations.

When Metal JIT kernels are unavailable (or disabled), every function here
falls back to pure MLX / NumPy equivalents with identical Q4_0 / SwiGLU math.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx

_KERNELS_DIR = Path(__file__).parent
_Q4_0_BLOCK_VALS = 32
_Q4_0_BLOCK_BYTES = 18


def _metal_kernels_available() -> bool:
    """Return True if Metal kernel sources and mlx.core.fast.metal_kernel are present."""
    sources = (
        _KERNELS_DIR / "flash_dequant.metal",
        _KERNELS_DIR / "swiglu_fused.metal",
    )
    if not all(path.exists() for path in sources):
        return False
    try:
        import mlx.core as mx
        return hasattr(mx, "fast") and hasattr(mx.fast, "metal_kernel")
    except ImportError:
        return False


_METAL_AVAILABLE = False  # Opt-in; default to portable MLX/NumPy fallback unless compiled/enabled


def _dequant_q4_0_reference(quantised: mx.array, rows: int, cols: int) -> mx.array:
    """Exact Q4_0 block dequantisation matching flash_dequant.metal.

    Each 18-byte Q4_0 block encodes 32 values:
      - bytes [0..1]: little-endian float16 scale
      - bytes [2..17]: 16 packed bytes (lo = b & 0x0F, hi = b >> 4), signed = nibble - 8
    """
    import mlx.core as mx
    import numpy as np

    total = rows * cols
    if total % _Q4_0_BLOCK_VALS != 0:
        raise ValueError(f"rows * cols ({total}) must be a multiple of {_Q4_0_BLOCK_VALS}")
    n_blocks = total // _Q4_0_BLOCK_VALS
    raw = np.asarray(quantised, dtype=np.uint8).reshape(n_blocks, _Q4_0_BLOCK_BYTES)

    scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
    packed = raw[:, 2:]  # (n_blocks, 16)
    lo = (packed & 0x0F).astype(np.int32) - 8
    hi = (packed >> 4).astype(np.int32) - 8

    nibbles = np.empty((n_blocks, _Q4_0_BLOCK_VALS), dtype=np.float32)
    nibbles[:, 0::2] = lo
    nibbles[:, 1::2] = hi

    out = (nibbles * scales).astype(np.float16).reshape(rows, cols)
    return mx.array(out, dtype=mx.float16)


def dequant_q4_0(
    quantised: mx.array,  # uint8, shape [n_blocks * 18]
    rows: int,
    cols: int,
) -> mx.array:
    """Dequantise GGUF Q4_0 quantised weights to float16."""
    if _METAL_AVAILABLE:
        return _metal_dequant_q4_0(quantised, rows, cols)
    return _dequant_q4_0_reference(quantised, rows, cols)


def swiglu_fused(gate: mx.array, up: mx.array) -> mx.array:
    """Fused SwiGLU: out = silu(gate) * up."""
    import mlx.core as mx
    if _METAL_AVAILABLE:
        return _metal_swiglu(gate, up)
    return mx.sigmoid(gate) * gate * up


def _metal_dequant_q4_0(q: mx.array, rows: int, cols: int) -> mx.array:
    """JIT-compile and run the flash_dequant_q4_0 Metal kernel."""
    import mlx.core as mx
    source = (_KERNELS_DIR / "flash_dequant.metal").read_text()
    kernel = mx.fast.metal_kernel(
        name="dequant_q4_0",
        input_names=["src", "rows", "cols"],
        output_names=["dst"],
        source=source,
    )
    n_blocks = (rows * cols) // _Q4_0_BLOCK_VALS
    out = kernel(  # type: ignore[call-arg]
        inputs=[q, mx.array(rows, dtype=mx.uint32), mx.array(cols, dtype=mx.uint32)],
        template=[("T", mx.float16)],
        grid=(n_blocks, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, cols)],
        output_dtypes=[mx.float16],
    )
    return out[0]


def _metal_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    """JIT-compile and run the swiglu_fused Metal kernel."""
    import mlx.core as mx
    source = (_KERNELS_DIR / "swiglu_fused.metal").read_text()
    n = gate.size
    kernel = mx.fast.metal_kernel(
        name="swiglu_fused",
        input_names=["gate", "up"],
        output_names=["out"],
        source=source,
    )
    out = kernel(  # type: ignore[call-arg]
        inputs=[gate, up],
        template=[("T", mx.float16)],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[mx.float16],
    )
    return out[0]
