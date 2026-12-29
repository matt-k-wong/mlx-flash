import mlx.core as mx
import mlx.nn as nn
import time

class PipelinedExecutor:
    """
    Executes a transformer layer by breaking it into sub-components and explicitly 
    interleaving I/O prefetch requests with GPU compute dispatches.
    
    This replaces the monolithic `layer.forward(x)` with a state machine that
    understands the sub-tensors (wqkv, wo, w_gate_up, w_down).
    """
    def __init__(self, mmap_cache):
        self.mmap_cache = mmap_cache
        # Issue #4: mx.gather_qmm materializes the FULL (num_experts, ...)
        # weight tensor on any gather, regardless of how few experts the
        # gather actually needs. _selective_loader reads just the needed
        # experts' rows directly from the safetensors file, bypassing the
        # full lazy tensor entirely. See _run_moe_selective below.
        self._selective_loader = None

    def _ensure_selective_loader(self):
        if self._selective_loader is not None:
            return self._selective_loader
        from ..moe.selective_expert_loader import SelectiveExpertLoader
        model_path = getattr(self.mmap_cache, "model_path", None) if self.mmap_cache else None
        if not model_path:
            raise RuntimeError(
                "SelectiveExpertLoader requires mmap_cache.model_path to be set "
                "(see the path-resolution fix in manager.py)"
            )
        self._selective_loader = SelectiveExpertLoader(model_path)
        return self._selective_loader

    def _selective_switch_mlp(self, x: mx.array, inds: mx.array, switch_mlp_module: nn.Module, layer_idx: int, pad_to: int = None) -> mx.array:
        """
        Mirrors SwitchMLP.__call__ (expand_dims -> fc1 -> activation -> fc2
        -> squeeze), but fc1/fc2 are computed against a small per-call
        tensor containing only the experts `inds` actually references for
        this chunk, loaded via SelectiveExpertLoader, instead of the
        module's own fc1.weight/fc2.weight (which would force gather_qmm to
        materialize the full expert tensor). Skips SwitchMLP's large-batch
        sort/unsort path since inputs here are always small per-chunk calls.

        `pad_to`, when given, pads the unique-expert set up to a fixed size
        with repeated (unused) ids before loading/gathering. Without this,
        the number of distinct experts routed to varies almost every call
        (different tokens route differently), so gather_qmm sees a
        different input shape nearly every time and MLX has to recompile a
        fresh kernel for each one instead of reusing a cached compiled
        kernel -- confirmed via profiling: this alone made real generation
        many times slower than an isolated same-shape benchmark suggested,
        with host memory climbing from the growing compiled-kernel cache
        (not reflected in mx.get_active_memory(), which is Metal-buffer-only
        and stayed flat throughout). Padding keeps gather_qmm's input shape
        constant across calls so the kernel is compiled once and reused.
        The padding ids are never referenced by local_indices (only real
        routed experts are), so their garbage content never affects output.
        """
        import numpy as np

        loader = self._ensure_selective_loader()
        prefix = loader.get_moe_prefix(layer_idx)

        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(inds)
        idx_np = np.array(indices).astype(np.int64)
        unique_ids = sorted(set(idx_np.reshape(-1).tolist()))
        if pad_to is not None and len(unique_ids) < pad_to:
            filler = unique_ids[0] if unique_ids else 0
            unique_ids = unique_ids + [filler] * (pad_to - len(unique_ids))
        id_to_local = {}
        for i, g in enumerate(unique_ids):
            id_to_local.setdefault(g, i)
        local_np = np.vectorize(id_to_local.get)(idx_np).astype(np.uint32)
        local_indices = mx.array(local_np)

        fc1, fc2 = switch_mlp_module.fc1, switch_mlp_module.fc2
        w1 = loader.get_expert_rows(f"{prefix}.fc1.weight", unique_ids)
        s1 = loader.get_expert_rows(f"{prefix}.fc1.scales", unique_ids)
        b1 = loader.get_expert_rows(f"{prefix}.fc1.biases", unique_ids)
        w2 = loader.get_expert_rows(f"{prefix}.fc2.weight", unique_ids)
        s2 = loader.get_expert_rows(f"{prefix}.fc2.scales", unique_ids)
        b2 = loader.get_expert_rows(f"{prefix}.fc2.biases", unique_ids)

        x = mx.gather_qmm(
            x, w1, s1, b1, rhs_indices=local_indices, transpose=True,
            group_size=fc1.group_size, bits=fc1.bits, mode=fc1.mode,
            sorted_indices=False,
        )
        x = switch_mlp_module.activation(x)
        x = mx.gather_qmm(
            x, w2, s2, b2, rhs_indices=local_indices, transpose=True,
            group_size=fc2.group_size, bits=fc2.bits, mode=fc2.mode,
            sorted_indices=False,
        )
        return x.squeeze(-2)

    def _run_moe_selective(self, h: mx.array, moe_module: nn.Module, layer_idx: int, pad_to: int = None) -> mx.array:
        """
        Replicates NemotronHMoE.__call__ (gate -> optional latent proj ->
        switch_mlp -> combine with gate scores -> optional latent unproj ->
        add shared experts) exactly, except switch_mlp is computed via
        _selective_switch_mlp instead of calling moe_module.switch_mlp
        directly -- see _selective_switch_mlp's docstring for why.
        """
        residuals = h
        inds, scores = moe_module.gate(h)

        x = h
        if getattr(moe_module, "moe_latent_size", None) is not None:
            x = moe_module.fc1_latent_proj(x)

        y = self._selective_switch_mlp(x, inds, moe_module.switch_mlp, layer_idx, pad_to=pad_to)
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)

        if getattr(moe_module, "moe_latent_size", None) is not None:
            y = moe_module.fc2_latent_proj(y)

        if getattr(moe_module, "shared_experts", None) is not None:
            y = y + moe_module.shared_experts(residuals)

        return y

    def _enqueue_tensor(self, layer_idx: int, tensor_name_hint: str):
        """Asks the background worker to load specific tensors based on name hints."""
        if not self.mmap_cache or getattr(self, 'disable_prefetch', False):
            return
            
        ranges = self.mmap_cache.get_layer_ranges(layer_idx)
        
        for mm, (start, end, filename, dtype) in ranges.items():
            align_bytes = 1
            if dtype == "q4_0": align_bytes = 18
            elif dtype == "q8_0": align_bytes = 34
            elif dtype.startswith("q"): align_bytes = 256

            # Notify bandwidth controller about incoming work
            if hasattr(self.mmap_cache.prefetch_worker.bandwidth_controller, 'enqueue_io'):
                self.mmap_cache.prefetch_worker.bandwidth_controller.enqueue_io(end - start)

            self.mmap_cache.prefetch_worker.enqueue(filename, start, end - start, layer_idx, align_bytes=align_bytes)

    def _wait_for_layer(self, layer_idx: int):
        if getattr(self, 'disable_prefetch', False):
            return
        if self.mmap_cache and hasattr(self.mmap_cache, 'wait_for_layer'):
            self.mmap_cache.wait_for_layer(layer_idx)

    def execute_moe_layer(self, x: mx.array, layer: nn.Module, layer_idx: int, moe_prefetcher, mask=None, cache=None) -> mx.array:
        from benchmarks.profiler.profiler import StreamingProfiler
        prof = StreamingProfiler()
        
        # ==========================================
        # PHASE 1: PRE-ATTENTION PIPELINE
        # ==========================================
        self._enqueue_tensor(layer_idx, "attention")
        
        t_p1_0 = time.perf_counter()
        if hasattr(layer, "input_layernorm"): h = layer.input_layernorm(x)
        elif hasattr(layer, "norm"): h = layer.norm(x)
        else: h = x
        mx.synchronize()
        prof.record_compute_interval(t_p1_0, time.perf_counter(), f"L{layer_idx}_p1_norm")
            
        # ==========================================
        # PHASE 2: ATTENTION OVERLAP
        # ==========================================
        self._wait_for_layer(layer_idx) 
        
        # IO: Instead of fetching the whole MLP, just fetch the tiny Router
        self._enqueue_tensor(layer_idx, "router")
        
        t_p2_0 = time.perf_counter()
        attn_module = getattr(layer, "self_attn", getattr(layer, "attention", None))
        if attn_module is not None:
            call_kwargs = {}
            if mask is not None: call_kwargs["mask"] = mask
            if cache is not None: call_kwargs["cache"] = cache
            
            attn_out = attn_module(h, **call_kwargs)
            attn_out = attn_out[0] if isinstance(attn_out, (list, tuple)) else attn_out
            x = x + attn_out
            mx.eval(x)
            mx.synchronize()
            prof.record_compute_interval(t_p2_0, time.perf_counter(), f"L{layer_idx}_p2_attn")
            
        # ==========================================
        # PHASE 3: MoE ROUTING & SPECULATIVE FETCH
        # ==========================================
        t_p3_0 = time.perf_counter()
        if hasattr(layer, "post_attention_layernorm"): h = layer.post_attention_layernorm(x)
        elif hasattr(layer, "norm_f"): h = layer.norm_f(x)
        else: h = x
            
        self._wait_for_layer(layer_idx) # Wait for router
        
        mlp_module = getattr(layer, "mlp", getattr(layer, "mixer", None))
        
        if mlp_module is not None and hasattr(mlp_module, "gate"):
            seq_len = h.shape[1] if len(h.shape) > 1 else 1
            
            # 1. GPU: Compute Router Logits
            router = mlp_module.gate
            if hasattr(router, "weight"):
                logits = mx.matmul(h, router.weight.T)
                if hasattr(router, "bias") and router.bias is not None:
                    logits = logits + router.bias
            else:
                logits = router(h)
                
            mx.eval(logits)
            mx.synchronize()
            prof.record_compute_interval(t_p3_0, time.perf_counter(), f"L{layer_idx}_p3_router")
            
            top_k = getattr(mlp_module, "num_experts_per_tok", getattr(mlp_module.config, "num_experts_per_tok", 2))
            
            if seq_len == 1:
                # ========================================================
                # FAST PATH: Single Token Decode (Streaming)
                # ========================================================
                import numpy as np
                np_logits = np.array(logits) 
                flat_logits = np_logits.flatten()
                
                if len(flat_logits) > top_k:
                    top_indices = np.argpartition(flat_logits, -top_k)[-top_k:]
                    top_indices = top_indices[np.argsort(flat_logits[top_indices])[::-1]]
                else:
                    top_indices = np.arange(len(flat_logits))
                    
                active_experts = top_indices.tolist()
                moe_prefetcher.update_history(layer_idx, active_experts)
                
                for exp_idx in active_experts:
                     if moe_prefetcher.cache.get(layer_idx, exp_idx) is None:
                         self._enqueue_tensor(layer_idx, f"experts.{exp_idx}")
                         
                self._wait_for_layer(layer_idx) 
                
                t_exp_0 = time.perf_counter()
                mlp_out = mlp_module(h)
                x = x + mlp_out
                mx.eval(x)
                mx.synchronize()
                prof.record_compute_interval(t_exp_0, time.perf_counter(), f"L{layer_idx}_p3_experts_decode")
                
            else:
                # ========================================================
                # BATCHED PATH: Expert Pre-Sorting (Prefill Phase)
                # ========================================================
                # Compute routing softmax
                scores = mx.softmax(logits, axis=-1)
                
                # Get top-k indices and values
                if hasattr(mx, "topk"):
                    top_scores, top_indices = mx.topk(scores, k=top_k, axis=-1)
                else:
                    top_indices = mx.argsort(scores, axis=-1)[..., -top_k:][..., ::-1]
                    top_scores = mx.take_along_axis(scores, top_indices, axis=-1)
                
                # Normalize scores correctly across the top-k experts
                denom = mx.sum(top_scores, axis=-1, keepdims=True)
                top_scores = top_scores / denom
                
                # Flatten for expert dispatch
                flat_indices = mx.reshape(top_indices, (-1,))
                flat_scores = mx.reshape(top_scores, (-1,))
                
                final_mlp_out = mx.zeros_like(h)
                
                import numpy as np
                unique_experts = np.unique(np.array(flat_indices)).tolist()
                
                # Dispatch prefetch for all needed experts
                for exp_idx in unique_experts:
                    if moe_prefetcher.cache.get(layer_idx, exp_idx) is None:
                        self._enqueue_tensor(layer_idx, f"experts.{exp_idx}")
                        
                # Execute expert by expert
                for exp_idx in unique_experts:
                    self._wait_for_layer(layer_idx)
                    
                    t_expert_s = time.perf_counter()
                    # 1. Find which tokens requested this expert
                    token_mask = (flat_indices == exp_idx)
                    full_indices = mx.arange(flat_indices.shape[0])
                    active_indices = full_indices[token_mask]
                    token_ids = active_indices // top_k
                    
                    if token_ids.shape[0] == 0:
                        continue
                        
                    expert_weights = flat_scores[token_mask]
                    expert_input = h[0, token_ids, :]
                    
                    expert_module = mlp_module.experts[exp_idx]
                    expert_out = expert_module(expert_input)
                    expert_out = expert_out * mx.expand_dims(expert_weights, axis=-1)
                    
                    final_mlp_out[0] = mx.scatter_add(final_mlp_out[0], token_ids, expert_out)
                    mx.eval(final_mlp_out)
                    mx.synchronize()
                    prof.record_compute_interval(t_expert_s, time.perf_counter(), f"L{layer_idx}_exp{exp_idx}")
                    
                x = x + final_mlp_out
            
        mx.eval(x)
        mx.synchronize()
        return x
    def execute_dense_layer(self, x: mx.array, layer: nn.Module, layer_idx: int, mask=None, cache=None) -> mx.array:
        from benchmarks.profiler.profiler import StreamingProfiler
        prof = StreamingProfiler()
        
        # ==========================================
        # PHASE 1: PRE-ATTENTION PIPELINE
        # ==========================================
        # IO: Start fetching Attention weights
        self._enqueue_tensor(layer_idx, "attention")
        
        # GPU: Input Norm (fast, requires no SSD weights)
        t_p1_0 = time.perf_counter()
        if hasattr(layer, "input_layernorm"):
            h = layer.input_layernorm(x)
        elif hasattr(layer, "norm"):
            h = layer.norm(x)
        else:
            h = x
        mx.synchronize()
        prof.record_compute_interval(t_p1_0, time.perf_counter(), f"L{layer_idx}_p1_norm")
            
        # ==========================================
        # PHASE 2: ATTENTION OVERLAP
        # ==========================================
        # Wait for Attention weights
        self._wait_for_layer(layer_idx) 
        
        # IO: The moment attention begins computing, prefetch the MLP
        self._enqueue_tensor(layer_idx, "mlp")
        
        # GPU: Attention computation
        t_p2_0 = time.perf_counter()
        attn_module = getattr(layer, "self_attn", getattr(layer, "attention", None))
        
        if attn_module is not None:
            call_kwargs = {}
            if mask is not None:
                # Support both array masks and the 'causal' string hint
                call_kwargs["mask"] = mask
            if cache is not None: call_kwargs["cache"] = cache
            
            attn_out = attn_module(h, **call_kwargs)
            attn_out = attn_out[0] if isinstance(attn_out, (list, tuple)) else attn_out
            
            x = x + attn_out
            
            # Force evaluation and memory clear before moving to MLP
            mx.eval(x)
            if cache is not None:
                 if hasattr(cache, "state") and cache.state is not None:
                     mx.eval(*[s for s in cache.state if s is not None])
                 elif hasattr(cache, "keys") and cache.keys is not None:
                     mx.eval(cache.keys, cache.values)
            mx.synchronize()
            prof.record_compute_interval(t_p2_0, time.perf_counter(), f"L{layer_idx}_p2_attn")
            
        # ==========================================
        # PHASE 3: MLP EXECUTION
        # ==========================================
        # GPU: Post-attention norm
        t_p3_0 = time.perf_counter()
        if hasattr(layer, "post_attention_layernorm"):
            h = layer.post_attention_layernorm(x)
        elif hasattr(layer, "norm_f"): # Specific to some architectures
             h = layer.norm_f(x)
        else:
            h = x
            
        # Wait for MLP weights (likely already loaded due to prefetch in Phase 2)
        self._wait_for_layer(layer_idx)
        
        # GPU: MLP computation
        mlp_module = getattr(layer, "mlp", getattr(layer, "mixer", None))
        if mlp_module is not None:
            mlp_out = mlp_module(h)
            x = x + mlp_out
            
        # Final layer sync
        mx.eval(x)
        mx.synchronize()
        prof.record_compute_interval(t_p3_0, time.perf_counter(), f"L{layer_idx}_p3_mlp")
        
        return x

    def execute_hybrid_block(self, x: mx.array, layer: nn.Module, layer_idx: int, mask=None, cache=None) -> mx.array:
        """
        Handles models whose decoder block has exactly one `mixer` submodule
        instead of a separate attention + MLP pair -- e.g. Nemotron-H, where
        each block picks its mixer type (Mamba2, Attention, plain MLP, or
        MoE) per-layer via a `block_type` attribute, and the block's own
        __call__ already knows the right call signature for each:

            hidden_states = self.norm(x)
            if block_type in ("M", "*"):
                hidden_states = self.mixer(hidden_states, mask=mask, cache=cache)
            else:
                hidden_states = self.mixer(hidden_states)
            return x + hidden_states

        execute_dense_layer's `getattr(layer, "mlp", getattr(layer, "mixer",
        None))` fallback does not know about this shape: for a Mamba2 ("M")
        or Attention ("*") block it ends up grabbing the SAME mixer that
        should have been called with mask/cache in the earlier attention
        phase, and calls it a second time with neither -- which crashes for
        Mamba2 (NemotronHMamba2Mixer.__call__ requires `mask`) and silently
        double-computes the mixer for Attention blocks. Any layer exposing a
        `block_type` attribute should be routed here instead.
        """
        h = layer.norm(x) if hasattr(layer, "norm") else x
        self._wait_for_layer(layer_idx)

        block_type = getattr(layer, "block_type", None)
        if block_type in ("M", "*"):
            # NemotronHMamba2Mixer.__call__'s `mask` parameter has no
            # default (unlike NemotronHAttention's), and the real backbone
            # (NemotronHModel.__call__) always calls layer(x, mask=mask,
            # cache=c) unconditionally -- `mask` legitimately evaluates to
            # None itself (create_ssm_mask returns None whenever the cache
            # object passed in has no real state yet, e.g. every fresh
            # request's first prefill call), but the PARAMETER must still
            # be bound. Conditionally omitting it when its value is None
            # (the previous behavior here) crashes with "missing 1 required
            # positional argument: 'mask'" on exactly that call. Always pass
            # both kwargs to match the real call exactly.
            mixer_out = layer.mixer(h, mask=mask, cache=cache)
        elif block_type == "E":
            # NemotronHMoE.__call__ is self-contained (its own gate + switch_mlp
            # dispatch, takes only x). _run_moe_selective replicates that
            # __call__ but computes switch_mlp against only the experts this
            # chunk's tokens actually route to (via SelectiveExpertLoader),
            # instead of calling layer.mixer directly -- which would force
            # mx.gather_qmm to materialize the FULL expert tensor regardless
            # of how few experts a chunk needs (issue #4). Chunking bounds
            # the token count per call; padding (see _selective_switch_mlp)
            # bounds the expert count per call to a fixed size so gather_qmm
            # doesn't need a fresh compiled kernel for almost every call.
            chunk_size = 4
            seq_total = h.shape[1] if h.ndim > 1 else 1
            top_k = getattr(layer.mixer.gate, "top_k", None)
            pad_to = chunk_size * top_k if top_k else None
            if seq_total <= chunk_size:
                mixer_out = self._run_moe_selective(h, layer.mixer, layer_idx, pad_to=pad_to)
            else:
                chunks = []
                for c0 in range(0, seq_total, chunk_size):
                    chunk_out = self._run_moe_selective(h[:, c0:c0 + chunk_size, :], layer.mixer, layer_idx, pad_to=pad_to)
                    mx.eval(chunk_out)
                    chunks.append(chunk_out)
                    mx.synchronize()
                mixer_out = mx.concatenate(chunks, axis=1)
        else:
            mixer_out = layer.mixer(h)

        mixer_out = mixer_out[0] if isinstance(mixer_out, (list, tuple)) else mixer_out
        x = x + mixer_out

        mx.eval(x)
        if cache is not None:
            if hasattr(cache, "state") and cache.state is not None:
                mx.eval(*[s for s in cache.state if s is not None])
            elif hasattr(cache, "keys") and cache.keys is not None:
                mx.eval(cache.keys, cache.values)
        mx.synchronize()

        return x
