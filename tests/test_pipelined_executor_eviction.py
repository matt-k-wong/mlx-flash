"""
Tests for PipelinedExecutor's budget-based eviction (_ensure_weight_index,
_evict_layer, _maybe_evict).

This machinery existed and was exercised live (manually, against a
locally-patched copy of the installed package) long before it was ever
committed to this repo -- execute_moe_layer already called
self._maybe_evict(layer_idx, layer) without the method being defined
anywhere, which raised AttributeError on every single call whenever
pipelined_execution=True (see mlx-flash#8). These tests cover the ported,
now-defined implementation, plus the cross-tree key-collision guard added
alongside it.
"""

import mlx.core as mx
import mlx.nn as nn

from mlx_flash.config import FlashConfig
from mlx_flash.pipeline.executor import PipelinedExecutor


class _FakeMmapCache:
    """Only .model_path is read by _ensure_weight_index; these tests set
    _layer_weight_index/_weight_handles directly, so it's never actually
    scanned."""
    def __init__(self, model_path):
        self.model_path = model_path


class _FakeLayer(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.self_attn = nn.Linear(n, n)


def test_evict_layer_skips_cross_tree_collision(tmp_model_dir):
    """A multimodal checkpoint can have a SEPARATE "...layers.N..." tree
    (e.g. a vision tower) whose keys collide on the same integer index as
    an LM decoder layer, because _ensure_weight_index's regex matches
    "layers.N." anywhere in the global key namespace with no awareness of
    which top-level module a key belongs to. _evict_layer must only apply
    a key whose top-level attribute actually exists on the layer_module
    being evicted, and must not raise on the foreign one."""
    executor = PipelinedExecutor(_FakeMmapCache(tmp_model_dir))
    layer = _FakeLayer()
    before_shape = layer.self_attn.weight.shape

    executor._layer_weight_index = {
        0: [
            "model.layers.0.self_attn.weight",
            "vision_tower.layers.0.attention.weight",  # foreign tree, same index
        ],
    }
    executor._weight_handles = {
        "model.layers.0.self_attn.weight": mx.array(layer.self_attn.weight),
        "vision_tower.layers.0.attention.weight": mx.zeros((9, 9)),
    }

    executor._evict_layer(0, layer)
    mx.eval(layer.self_attn.weight)
    assert layer.self_attn.weight.shape == before_shape


def test_evict_layer_noop_when_layer_not_indexed(tmp_model_dir):
    """A layer_idx with nothing in the index (e.g. never materialized)
    must be a quiet no-op, not an error."""
    executor = PipelinedExecutor(_FakeMmapCache(tmp_model_dir))
    executor._layer_weight_index = {}
    executor._weight_handles = {}
    executor._evict_layer(0, _FakeLayer())  # must not raise


def test_maybe_evict_enforces_budget_and_keeps_most_recent_layer(tmp_model_dir, monkeypatch):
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
    executor = PipelinedExecutor(_FakeMmapCache(tmp_model_dir))
    executor.config = cfg

    layers = {i: _FakeLayer(8) for i in range(5)}
    executor._layer_weight_index = {
        i: [f"model.layers.{i}.self_attn.weight"] for i in layers
    }
    executor._weight_handles = {
        f"model.layers.{i}.self_attn.weight": mx.array(l.self_attn.weight)
        for i, l in layers.items()
    }

    for i, l in layers.items():
        mx.eval(l.self_attn.weight)
        executor._maybe_evict(i, l)

    assert executor._materialized_layers == [4]


def test_maybe_evict_is_noop_without_budget_config(tmp_model_dir):
    """_maybe_evict is called unconditionally at the end of every
    execute_*_layer method -- it must do nothing (not crash) when eviction
    isn't configured, so existing non-pipelined / no-budget call sites are
    unaffected."""
    executor = PipelinedExecutor(_FakeMmapCache(tmp_model_dir))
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
