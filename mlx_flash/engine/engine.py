from typing import Any, Dict, Generator, Iterator, Optional, Tuple, Union
from pathlib import Path
import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
import gc

from ..config import FlashConfig
from .hooks import ExecutionContext, ExecutionGraph, InferenceHook
from .strategies import LayerStrategy, StandardStrategy

class StreamingProxy(nn.Module):
    """
    Wraps a single transformer layer to intercept execution.
    Forces synchronous evaluation to enable out-of-core weight streaming.
    """
    def __init__(self, layer: nn.Module, layer_idx: int, engine: 'FlashEngine'):
        super().__init__()
        # Use object.__setattr__ to avoid nn.Module dependency tracking
        object.__setattr__(self, "layer", layer)
        object.__setattr__(self, "layer_idx", layer_idx)
        object.__setattr__(self, "engine", engine)

    def __call__(self, x: mx.array, *args, **kwargs) -> mx.array:
        # Create a transient execution context for hooks
        #
        # mask/cache aren't always the 1st/2nd extra positional args --
        # Llama/Nemotron-H/Qwen3-MoE's layer __call__ is (x, mask, cache),
        # but e.g. Ministral3/Devstral's TransformerBlock.__call__ is (x,
        # attn_scale, mask, cache), inserting attn_scale before mask. The
        # old fixed-position guess took attn_scale as mask and the real
        # mask as cache, silently dropping the real cache object entirely
        # (confirmed crash: cache.offset raised on the mask value, which is
        # a plain string/array with no such attribute). Bind by the wrapped
        # layer's own parameter NAMES instead, so this works regardless of
        # what else that signature puts between x and mask/cache.
        try:
            import inspect
            sig = inspect.signature(self.layer.__call__)
            bound = sig.bind_partial(x, *args, **kwargs)
            mask = bound.arguments.get("mask", kwargs.get("mask"))
            cache_entry = bound.arguments.get("cache", kwargs.get("cache"))
        except (TypeError, ValueError):
            # Signature couldn't be bound (unexpected for a real nn.Module
            # layer) -- fall back to the old positional guess rather than
            # crash outright.
            mask = args[0] if len(args) > 0 else kwargs.get("mask")
            cache_entry = args[1] if len(args) > 1 else kwargs.get("cache")

        ctx = ExecutionContext(self.engine, x, mask, cache_entry)
        ctx.layer_idx = self.layer_idx
        ctx.has_mask = mask is not None
        ctx.has_cache = cache_entry is not None
        ctx.cache_entry = cache_entry

        # 1. Trigger pre-layer hooks (e.g. Predictive Prefetch)
        self.engine.registry.dispatch("on_layer_start", ctx, self.layer)
        
        # 2. Execute layer logic via the assigned strategy
        # PipeliningHook populates engine.layer_strategies (and/or ctx.metadata)
        strategy = (
            ctx.metadata.get(f'strategy_{self.layer_idx}')
            or self.engine.layer_strategies.get(self.layer_idx, self.engine.default_strategy)
        )
        h = strategy.execute(ctx, self.layer)
        
        # 3. Trigger post-layer hooks
        self.engine.registry.dispatch("on_layer_end", ctx, self.layer)
        
        return h

    def __getattr__(self, name):
        return getattr(self.layer, name)

class FlashEngine(nn.Module):
    """
    A modular, hook-based orchestration engine for executing MLX models.
    Achieves quality by patching the original model's layers rather than 
    re-implementing the transformer loop.
    """
    def __init__(self, model: nn.Module, tokenizer: Any, config: FlashConfig, model_path: Optional[Union[str, Path]] = None):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.registry = ExecutionGraph()
        self.model_path = Path(model_path) if model_path else None
        
        # Register standard hooks
        from .hooks import PipeliningHook, TilingHook, DiagnosticsHook
        self.registry.add_node(DiagnosticsHook(self.config))
        self.registry.add_node(PipeliningHook(self.config))
        self.registry.add_node(TilingHook(self.config))
        
        # 1. Structural Phase (Tiling, etc.)
        self.model = self.registry.dispatch_reduce("on_model_load", model)
        
        # 2. Patching Phase: Wrap layers in StreamingProxies
        inner = getattr(self.model, "model", getattr(self.model, "backbone", self.model))
        layers_list = getattr(inner, "layers", getattr(inner, "h", getattr(inner, "blocks", [])))
        
        for i, layer in enumerate(layers_list):
            layers_list[i] = StreamingProxy(layer, i, self)
            
        self.layers = layers_list
        self._n_layers = len(self.layers)
        
        # The default strategy for math execution (handles sync + profiler intervals)
        self.default_strategy = StandardStrategy()
        self.layer_strategies: Dict[int, LayerStrategy] = {}
        
        # Reset profiler
        try:
            from benchmarks.profiler.profiler import StreamingProfiler
            StreamingProfiler().reset()
        except ImportError: pass

    def parameters(self): return self.model.parameters()

    def make_cache(self):
        if hasattr(self.model, "make_cache"):
            return self.model.make_cache()
        # mlx-lm >= 0.31 models have no make_cache(); build the default cache.
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def __call__(self, *args, **kwargs) -> mx.array:
        """
        Delegates back to the original model. 
        The patched layers will handle the synchronous streaming.
        """
        # We need to inform the registry about the generation lifecycle
        x = args[0] if len(args) > 0 else kwargs.get("x")
        ctx = ExecutionContext(self, x)
        
        if not hasattr(self, '_warmup_done'):
            self._warmup_done = True
            self._is_warmup = True
        else: self._is_warmup = False

        self.registry.dispatch("on_generation_start", ctx)
        
        # Execute original model logic (Embedding -> Patched Layers -> Norm -> Head)
        # Since we've patched self.model.layers IN PLACE, this call will
        # automatically use our StreamingProxies.
        # In mlx-lm >=0.31, Model.__call__ does not accept a 'mask' kwarg —
        # the model builds its own attention mask internally.  Strip it here.
        fwd_kwargs = {k: v for k, v in kwargs.items() if k != "mask"}
        logits = self.model(*args, **fwd_kwargs)
        
        self.registry.dispatch("on_generation_end", ctx)
        return logits

    def stream_generate(self, prompt: str, max_tokens: int = 100, **kwargs) -> Generator[str, None, None]:
        """Provides the exact same generation interface as mlx_lm."""
        temp = kwargs.pop("temperature", kwargs.pop("temp", 0.0))
        kwargs["sampler"] = make_sampler(temp=temp)
        kwargs["max_tokens"] = max_tokens
        
        prompt_arr = mx.array(self.tokenizer.encode(prompt)) if isinstance(prompt, str) else mx.array(prompt)
        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()

        # generate_step will call our patched model's __call__
        for token, _ in generate_step(prompt_arr, self, **kwargs):
            tid = token.item() if hasattr(token, "item") else token
            detokenizer.add_token(tid)
            yield detokenizer.last_segment
            if tid == self.tokenizer.eos_token_id: break
        
        detokenizer.finalize()
        yield detokenizer.last_segment

    def shutdown(self):
        self.registry.dispatch("on_shutdown")
