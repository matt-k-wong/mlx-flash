"""
Tests for PipelinedExecutor's budget-based eviction (_ensure_weight_index,
_evict_layer, _maybe_evict).

This machinery existed and was exercised live (manually, against a
locally-patched copy of the installed package) long before it was ever
committed to this repo -- execute_moe_layer already called
self._maybe_evict(layer_idx, layer) without the method being defined
anywhere, which raised AttributeError on every single call whenever
pipelined_execution=True (see mlx-flash#8). These tests cover the ported,
now-defined implementation, the cross-tree key-collision guard added
alongside it, and a follow-up fix for a permanent-memory-pin bug found
while investigating #8 further: _ensure_weight_index used to cache one
mx.load()-backed array per weight key for the executor's whole lifetime,
and evaluating any array derived from that cached handle (via
mx.array(handle)) also evaluates the handle itself, since it's a
dependency in the same lazy graph -- so the handle's buffer stayed
permanently resident after the very first eviction cycle touched it, even
though the *derived* copy was correctly freed every cycle after that. The
fix re-mx.load()s the needed file fresh on every eviction instead.
"""

import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_flash.config import FlashConfig
from mlx_flash.pipeline.executor import PipelinedExecutor


def _mem():
    try:
        return mx.get_active_memory()
    except AttributeError:
        return mx.metal.get_active_memory()


def _write_safetensors(path: Path, tensors: dict) -> None:
    """tensors: {key: (np.ndarray, dtype_str)}"""
    header = {}
    data_parts = []
    offset = 0
    for name, (arr, dtype_str) in tensors.items():
        data = arr.tobytes()
        header[name] = {"dtype": dtype_str, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        data_parts.append(data)
        offset += len(data)
    header_json = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for d in data_parts:
            f.write(d)


class _FakeMmapCache:
    """Only .model_path is read by _ensure_weight_index; these tests set
    _layer_weight_index/_key_to_file directly, so it's never actually
    scanned."""
    def __init__(self, model_path):
        self.model_path = model_path


class _FakeLayer(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.self_attn = nn.Linear(n, n, bias=False)


def test_evict_layer_skips_cross_tree_collision(tmp_path):
    """A multimodal checkpoint can have a SEPARATE "...layers.N..." tree
    (e.g. a vision tower) whose keys collide on the same integer index as
    an LM decoder layer, because _ensure_weight_index's regex matches
    "layers.N." anywhere in the global key namespace with no awareness of
    which top-level module a key belongs to. _evict_layer must only apply
    a key whose top-level attribute actually exists on the layer_module
    being evicted, and must not raise on the foreign one."""
    layer = _FakeLayer()
    before_shape = layer.self_attn.weight.shape

    sf = tmp_path / "model.safetensors"
    _write_safetensors(sf, {
        "model.layers.0.self_attn.weight": (np.array(layer.self_attn.weight, copy=True), "F32"),
        "vision_tower.layers.0.attention.weight": (np.zeros((9, 9), dtype=np.float32), "F32"),
    })

    executor = PipelinedExecutor(_FakeMmapCache(tmp_path))
    executor._layer_weight_index = {
        0: ["model.layers.0.self_attn.weight", "vision_tower.layers.0.attention.weight"],
    }
    executor._key_to_file = {
        "model.layers.0.self_attn.weight": sf,
        "vision_tower.layers.0.attention.weight": sf,
    }

    executor._evict_layer(0, layer)
    mx.eval(layer.self_attn.weight)
    assert layer.self_attn.weight.shape == before_shape


def test_evict_layer_noop_when_layer_not_indexed(tmp_path):
    """A layer_idx with nothing in the index (e.g. never materialized)
    must be a quiet no-op, not an error."""
    executor = PipelinedExecutor(_FakeMmapCache(tmp_path))
    executor._layer_weight_index = {}
    executor._key_to_file = {}
    executor._evict_layer(0, _FakeLayer())  # must not raise


def test_evict_layer_does_not_permanently_pin_memory_via_shared_handle(tmp_path):
    """Regression for the permanent-pin bug: running _evict_layer twice in
    a row for the SAME layer (simulating two real eviction cycles) must
    not leave the first cycle's buffer resident forever. Before the fix,
    the second eviction's materialize+free cycle left exactly one layer's
    worth of memory permanently stuck, because the cached mx.load()
    handle from the first call was kept alive and got evaluated too."""
    n = 512  # big enough tensor that a permanently-pinned copy is clearly visible
    layer = _FakeLayer(n)
    sf = tmp_path / "model.safetensors"
    _write_safetensors(sf, {
        "model.layers.0.self_attn.weight": (np.array(layer.self_attn.weight, copy=True), "F32"),
    })

    executor = PipelinedExecutor(_FakeMmapCache(tmp_path))
    executor._layer_weight_index = {0: ["model.layers.0.self_attn.weight"]}
    executor._key_to_file = {"model.layers.0.self_attn.weight": sf}

    def materialize_then_evict():
        # Mimic a real forward pass touching the layer (materializing it)
        # followed by eviction re-lazifying it.
        mx.eval(layer.self_attn.weight)
        mx.synchronize()
        executor._evict_layer(0, layer)
        mx.eval(layer.self_attn.weight)
        mx.synchronize()
        mx.clear_cache()
        return _mem()

    mem_after_first_cycle = materialize_then_evict()
    mem_after_second_cycle = materialize_then_evict()

    # A real per-cycle leak would show mem growing by roughly one more
    # tensor's worth on the second cycle; with the fix, repeated cycles
    # must not keep accumulating.
    assert mem_after_second_cycle <= mem_after_first_cycle * 1.05


def test_maybe_evict_enforces_budget_and_keeps_most_recent_layer(tmp_path, monkeypatch):
    """Once active memory exceeds ram_budget_gb, the oldest materialized
    layers must be evicted (down to the single most-recently-run one,
    which is never evicted so it isn't immediately reloaded next call).

    Active memory is pinned to an arbitrarily large constant so the test
    doesn't depend on how much real Metal memory happens to be in use by
    the rest of the process -- the loop's own `len(...) > 1` half of the
    condition is what's actually under test here."""
    import mlx_flash.pipeline.executor as executor_mod
    monkeypatch.setattr(executor_mod.mx, "get_active_memory", lambda: 999 * 1024**3)

    cfg = FlashConfig(enabled=True, pipelined_execution=True, ram_budget_gb=0.1)
    executor = PipelinedExecutor(_FakeMmapCache(tmp_path))
    executor.config = cfg

    layers = {i: _FakeLayer(8) for i in range(5)}
    sf = tmp_path / "model.safetensors"
    _write_safetensors(sf, {
        f"model.layers.{i}.self_attn.weight": (np.array(l.self_attn.weight, copy=True), "F32")
        for i, l in layers.items()
    })
    executor._layer_weight_index = {i: [f"model.layers.{i}.self_attn.weight"] for i in layers}
    executor._key_to_file = {f"model.layers.{i}.self_attn.weight": sf for i in layers}

    for i, l in layers.items():
        mx.eval(l.self_attn.weight)
        executor._maybe_evict(i, l)

    assert executor._materialized_layers == [4]


def test_maybe_evict_is_noop_without_budget_config(tmp_path):
    """_maybe_evict is called unconditionally at the end of every
    execute_*_layer method -- it must do nothing (not crash) when eviction
    isn't configured, so existing non-pipelined / no-budget call sites are
    unaffected."""
    executor = PipelinedExecutor(_FakeMmapCache(tmp_path))
    layer = _FakeLayer()

    executor._maybe_evict(0, layer)  # config is None
    assert executor._materialized_layers == []

    executor.config = FlashConfig(enabled=True, pipelined_execution=False)
    executor._maybe_evict(0, layer)
    assert executor._materialized_layers == []

    # ram_budget_gb=None bypasses FlashConfig.validate()'s minimum check
    # (which only applies at construction time) via direct attribute
    # assignment, to exercise _maybe_evict's own falsy-budget guard.
    no_budget_cfg = FlashConfig(enabled=True, pipelined_execution=True, ram_budget_gb=0.5)
    no_budget_cfg.ram_budget_gb = None
    executor.config = no_budget_cfg
    executor._maybe_evict(0, layer)
    assert executor._materialized_layers == []


def test_pipelining_hook_passes_config_to_executor(tmp_model_dir):
    """PipeliningHook must pass its FlashConfig into PipelinedExecutor, or
    ram_budget_gb eviction can never activate regardless of what the user
    sets. Also exercises execute_dense_layer's own _maybe_evict call
    end-to-end through a real forward pass."""
    import mlx_lm

    from mlx_flash.engine.engine import FlashEngine

    model, tokenizer = mlx_lm.load(str(tmp_model_dir), lazy=True)
    cfg = FlashConfig(enabled=True, pipelined_execution=True, ram_budget_gb=2.0)
    engine = FlashEngine(model, tokenizer, cfg, model_path=tmp_model_dir)

    tokens = mx.array([[1, 2, 3]])
    mx.eval(engine(tokens))

    hook = engine.registry.nodes["PipeliningHook"]
    assert hook._executor.config is cfg
    assert hook._executor.config.ram_budget_gb == 2.0
