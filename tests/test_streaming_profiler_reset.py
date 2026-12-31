"""
Tests that StreamingProfiler is reset at the start of each new generation
request, not just once at model-load time.

StreamingProfiler is a process-wide singleton. FlashEngine.__init__ called
StreamingProfiler().reset() exactly once, but FlashEngine.__call__ runs on
EVERY forward pass -- every prefill chunk and every decode step, not once
per generate() call -- so without a reset tied to request boundaries, its
io/compute interval lists grew unbounded for the engine's whole lifetime,
including across separate generate() calls in a long-running process such
as a server (see mlx-flash#8). FlashEngine.__call__ now resets the profiler
whenever the cache it's given is a fresh one (first entry's .offset == 0),
since that only happens at the start of a genuinely new request, never on
a later decode step or chunked-prefill sub-call within the same request.
"""

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache

from mlx_flash.config import FlashConfig
from mlx_flash.engine.engine import FlashEngine


def _make_engine(tmp_model_dir):
    model, tokenizer = mlx_lm.load(str(tmp_model_dir), lazy=True)
    cfg = FlashConfig(enabled=True)
    return FlashEngine(model, tokenizer, cfg, model_path=tmp_model_dir), model


def test_profiler_resets_on_new_generation_not_on_decode_step(tmp_model_dir):
    from benchmarks.profiler.profiler import StreamingProfiler

    engine, model = _make_engine(tmp_model_dir)
    tokens = mx.array([[1, 2, 3]])
    prof = StreamingProfiler()

    # First call after construction is treated as warmup and must not
    # apply the reset logic either way; just get it out of the way.
    mx.eval(engine(tokens, cache=make_prompt_cache(model)))

    # Start of a new generation: a fresh cache (offset == 0) must clear
    # out any state left over from a previous, unrelated request.
    cache = make_prompt_cache(model)
    assert cache[0].offset == 0
    prof.compute_intervals.append(("sentinel_prev_request", 0.0, 0.0))
    mx.eval(engine(tokens, cache=cache))
    assert not any(iv[0] == "sentinel_prev_request" for iv in prof.compute_intervals)

    # A later decode step *within the same request* (offset now > 0) must
    # NOT trigger a reset -- it would wipe out this request's own stats
    # mid-generation.
    cache[0].offset = 5
    prof.compute_intervals.append(("sentinel_same_request", 0.0, 0.0))
    mx.eval(engine(tokens, cache=cache))
    assert any(iv[0] == "sentinel_same_request" for iv in prof.compute_intervals)

    # A genuinely new generation (brand new cache, offset back to 0) must
    # reset again, clearing out the previous request's leftover sentinel.
    cache2 = make_prompt_cache(model)
    assert cache2[0].offset == 0
    mx.eval(engine(tokens, cache=cache2))
    assert not any(iv[0] == "sentinel_same_request" for iv in prof.compute_intervals)


def test_profiler_reset_tolerates_missing_cache(tmp_model_dir):
    """The reset check must degrade to a no-op, not crash, when a call
    site passes no cache kwarg at all (valid today -- FlashEngine.__call__
    doesn't require one)."""
    engine, model = _make_engine(tmp_model_dir)
    tokens = mx.array([[1, 2, 3]])

    mx.eval(engine(tokens))  # warmup, no cache kwarg at all
    mx.eval(engine(tokens))  # no cache kwarg, post-warmup
