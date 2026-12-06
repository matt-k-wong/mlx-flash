"""Unit tests for mlx_flash.kernels reference Q4_0 dequantisation and SwiGLU."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx_flash.kernels import dequant_q4_0, swiglu_fused


def test_dequant_q4_0_exact_block_layout():
    # Two Q4_0 blocks -> 64 values (2 x 32)
    scale_0 = np.float16(0.5)
    scale_1 = np.float16(2.0)

    block_0 = np.zeros(18, dtype=np.uint8)
    block_0[:2] = np.array([scale_0], dtype=np.float16).view(np.uint8)
    # lo=0 (-8), hi=15 (+7) -> byte 0xF0
    block_0[2:] = 0xF0

    block_1 = np.zeros(18, dtype=np.uint8)
    block_1[:2] = np.array([scale_1], dtype=np.float16).view(np.uint8)
    # lo=9 (+1), hi=7 (-1) -> byte 0x79
    block_1[2:] = 0x79

    packed = mx.array(np.concatenate([block_0, block_1]), dtype=mx.uint8)
    out = np.asarray(dequant_q4_0(packed, rows=2, cols=32))

    assert out.shape == (2, 32)
    assert out.dtype == np.float16
    assert np.allclose(out[0, 0::2], -4.0)
    assert np.allclose(out[0, 1::2], 3.5)
    assert np.allclose(out[1, 0::2], 2.0)
    assert np.allclose(out[1, 1::2], -2.0)


def test_swiglu_fused_matches_reference():
    gate = mx.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=mx.float32)
    up = mx.array([1.0, 2.0, 3.0, -1.0, 0.5], dtype=mx.float32)
    out = np.asarray(swiglu_fused(gate, up))
    ref = np.asarray(mx.sigmoid(gate) * gate * up)
    assert np.allclose(out, ref, atol=1e-6)
