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
    def __init__(self, mmap_cache, config=None):
        self.mmap_cache = mmap_cache
        self.config = config
        # Budget-based eviction state: tracks which decoder layers currently
        # hold materialized (non-lazy) weights, so _maybe_evict (below) can
        # re-lazify the oldest ones once active Metal memory exceeds
        # config.ram_budget_gb. Separate from, and new relative to, the
        # library's own FlashLLM/generation.py eviction attempt -- that one
        # produces wrong output even with eviction disabled (see issue
        # tracker), so this re-applies the same "re-lazify weights from a
        # cached lazy handle" idea inside the execute_*_layer methods below
        # instead, which is the path FlashEngine/StreamingProxy actually use.
        self._materialized_layers = []
        self._all_layers = {}
        self._layer_weight_index = None
        self._key_to_file = None
        # Issue #4: mx.gather_qmm materializes the FULL (num_experts, ...)
        # weight tensor on any gather, regardless of how few experts the
        # gather actually needs. _selective_loader reads just the needed
        # experts' rows directly from the safetensors file, bypassing the
        # full lazy tensor entirely. See _run_moe_selective below.
        self._selective_loader = None

    def _ensure_weight_index(self):
        """Build a layer_idx -> [safetensors keys] index and a key -> source
        file index, once, from the model's own safetensors files. Does NOT
        cache any mx.load()-backed array: evaluating an array derived from
        a cached handle (mx.array(handle)) also evaluates the handle itself,
        since it's a dependency in the same lazy graph -- and because that
        handle would otherwise be kept alive for the executor's whole
        lifetime, its buffer would then stay permanently resident even
        after the *derived* copy is correctly evicted later. Verified via
        isolated microbenchmark: one long-lived mx.load() handle, reused
        across repeated mx.array(handle) -> eval -> del cycles, leaves
        exactly one tensor's worth of memory permanently resident after the
        first cycle; a brand new mx.load() call per cycle frees back to
        zero every time. _evict_layer below re-mx.load()s the needed
        file(s) fresh on every eviction instead of reusing a cached handle."""
        if self._layer_weight_index is not None:
            return
        self._layer_weight_index = {}
        self._key_to_file = {}
        model_path = getattr(self.mmap_cache, "model_path", None) if self.mmap_cache else None
        if not model_path:
            return
        import json
        import re
        import struct
        from pathlib import Path
        layer_regex = re.compile(r'\b(?:layers|h|blocks)\.(\d+)\.')
        for sf in sorted(Path(model_path).glob("*.safetensors")):
            try:
                with open(sf, "rb") as f:
                    header_len = struct.unpack('<Q', f.read(8))[0]
                    header = json.loads(f.read(header_len).decode('utf-8'))
                keys_in_file = [k for k in header if k != "__metadata__"]
                for key in keys_in_file:
                    self._key_to_file[key] = sf
                    m = layer_regex.search(key)
                    if m:
                        self._layer_weight_index.setdefault(int(m.group(1)), []).append(key)
            except Exception:
                continue

    def _evict_layer(self, layer_idx: int, layer_module: nn.Module):
        """Replace layer_module's weights with fresh, unevaluated arrays that
        point at the same lazy (mmap-backed) handle. This drops the only
        Python/MLX reference to the currently-materialized values so they can
        be garbage collected, while the next access re-reads identical bytes
        from the same underlying file -- numerically a no-op, memory-wise a
        release."""
        self._ensure_weight_index()
        keys = self._layer_weight_index.get(layer_idx)
        if not keys:
            return
        import re
        local_regex = re.compile(rf".*?\b(?:layers|h|blocks)\.{layer_idx}\.(.*)")

        # Group by source file so a file holding several of this layer's
        # keys is only re-mx.load()'d once per eviction, not once per key.
        files_needed = {}
        for key in keys:
            sf = self._key_to_file.get(key)
            if sf is not None:
                files_needed.setdefault(sf, []).append(key)

        fresh = []
        for sf, sf_keys in files_needed.items():
            loaded = mx.load(str(sf))  # fresh handle every eviction -- see _ensure_weight_index's docstring
            for key in sf_keys:
                arr = loaded.get(key)
                if arr is None:
                    continue
                m = local_regex.match(key)
                if not m:
                    continue
                local_key = m.group(1)
                # A multimodal checkpoint can have a SEPARATE "layers.N." tree
                # (e.g. a vision tower) whose keys collide on the same integer
                # index as this LM decoder layer -- _layer_weight_index is built
                # from a global regex match with no awareness of which
                # top-level module a key belongs to. Only accept a key whose
                # top-level attribute actually exists on THIS layer_module, so
                # an unrelated tree's weights are never attempted here.
                top_attr = local_key.split(".", 1)[0]
                if not hasattr(layer_module, top_attr):
                    continue
                fresh.append((local_key, arr))
        if fresh:
            layer_module.load_weights(fresh, strict=False)

    def _maybe_evict(self, layer_idx: int, layer_module: nn.Module):
        """Called after a layer's forward pass completes. Tracks which
        layers are currently materialized and, once active Metal memory
        exceeds config.ram_budget_gb, re-lazifies the oldest ones until back
        under budget. Never evicts the layer that just ran, to avoid
        immediately reloading it on the very next call."""
        if self.config is None or not getattr(self.config, "pipelined_execution", False):
            return
        ram_budget_gb = getattr(self.config, "ram_budget_gb", None)
        if not ram_budget_gb:
            return
        self._all_layers[layer_idx] = layer_module
        if layer_idx in self._materialized_layers:
            self._materialized_layers.remove(layer_idx)
        self._materialized_layers.append(layer_idx)

        budget_bytes = int(ram_budget_gb * 1024 ** 3)
        try:
            mem_active = mx.get_active_memory()
        except AttributeError:
            mem_active = mx.metal.get_active_memory()

        debug = getattr(self.config, "debug", False)
        if debug:
            import sys as _sys
            print(f"[flash-evict] L{layer_idx}: materialized={self._materialized_layers} "
                  f"mem_active={mem_active/1e9:.3f}GB budget={budget_bytes/1e9:.3f}GB", file=_sys.stderr)
        while len(self._materialized_layers) > 1 and mem_active > budget_bytes:
            oldest = self._materialized_layers.pop(0)
            oldest_module = self._all_layers.get(oldest)
            before = mem_active
            if oldest_module is not None:
                self._evict_layer(oldest, oldest_module)
            mx.synchronize()
            mx.clear_cache()
            try:
                mem_active = mx.get_active_memory()
            except AttributeError:
                mem_active = mx.metal.get_active_memory()
            if debug:
                import sys as _sys
                print(f"[flash-evict] evicted L{oldest}: {before/1e9:.3f}GB -> {mem_active/1e9:.3f}GB", file=_sys.stderr)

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

    def _selective_qmm(self, x: mx.array, sub_linear: nn.Module, key_prefix: str, loader, unique_ids, local_indices) -> mx.array:
        """
        Runs one quantized expert sub-linear (fc1/fc2/gate_proj/up_proj/
        down_proj) against only the rows in `unique_ids`, mirroring
        QuantizedSwitchLinear.__call__ exactly: gather_qmm against
        weight/scales/biases, plus the additive per-expert `bias` term when
        the module has one -- bias=True is that class's own default, so
        this isn't a rare case to skip, and _selective_switch_mlp/
        _selective_switch_glu silently omitting it (as they did before this
        fix) would compute wrong output on any model whose expert
        sub-linears carry a bias, with no crash to reveal it.

        Raises rather than silently computing wrong output if the module
        uses global_scale quantization: SelectiveExpertLoader's index only
        covers >=2D fused tensors (see its _build_index), so a 1D
        per-expert global_scale tensor is never indexed and can't be
        selectively loaded by this loader as written. No model using
        global_scale=True quantization has been available to verify a real
        fix against, so this fails loudly instead of guessing.
        """
        if getattr(sub_linear, "global_scale", None) is not None:
            raise RuntimeError(
                f"{key_prefix} uses global_scale quantization, which "
                "selective expert loading doesn't support yet -- "
                "SelectiveExpertLoader only indexes >=2D per-expert "
                "tensors. Refusing to silently compute wrong output."
            )
        w = loader.get_expert_rows(f"{key_prefix}.weight", unique_ids)
        s = loader.get_expert_rows(f"{key_prefix}.scales", unique_ids)
        b = loader.get_expert_rows(f"{key_prefix}.biases", unique_ids) if sub_linear.biases is not None else None
        x = mx.gather_qmm(
            x, w, s, b, rhs_indices=local_indices, transpose=True,
            group_size=sub_linear.group_size, bits=sub_linear.bits, mode=sub_linear.mode,
            sorted_indices=False,
        )
        if hasattr(sub_linear, "bias"):
            bias_rows = loader.get_expert_rows(f"{key_prefix}.bias", unique_ids)
            x = x + mx.expand_dims(bias_rows[local_indices], -2)
        return x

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
        x = self._selective_qmm(x, fc1, f"{prefix}.fc1", loader, unique_ids, local_indices)
        x = switch_mlp_module.activation(x)
        x = self._selective_qmm(x, fc2, f"{prefix}.fc2", loader, unique_ids, local_indices)
        return x.squeeze(-2)

    def _selective_switch_glu(self, x: mx.array, inds: mx.array, switch_glu_module: nn.Module, layer_idx: int, pad_to: int = None) -> mx.array:
        """
        Mirrors SwitchGLU.__call__ (expand_dims -> up_proj/gate_proj ->
        SwiGLU activation -> down_proj -> squeeze), the Qwen3-MoE-style
        counterpart of _selective_switch_mlp (NemotronHMoE's SwitchMLP):
        SwitchGLU has three quantized sub-linears (gate_proj/up_proj/
        down_proj) instead of SwitchMLP's two (fc1/fc2), and a SwiGLU
        activation taking both up and gate projections instead of a single
        ReLU2. Otherwise this is the same fix for the same reason: computes
        each sub-linear against a small per-call tensor containing only the
        experts `inds` actually references, loaded via SelectiveExpertLoader,
        instead of calling the module's own gate_proj/up_proj/down_proj
        (which would force gather_qmm to materialize the FULL expert
        tensor). Skips SwitchGLU's large-batch sort/unsort path since inputs
        here are always small per-chunk calls. See _selective_switch_mlp's
        docstring for why `pad_to` matters.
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

        gate_proj, up_proj, down_proj = switch_glu_module.gate_proj, switch_glu_module.up_proj, switch_glu_module.down_proj
        x_up = self._selective_qmm(x, up_proj, f"{prefix}.up_proj", loader, unique_ids, local_indices)
        x_gate = self._selective_qmm(x, gate_proj, f"{prefix}.gate_proj", loader, unique_ids, local_indices)
        x = switch_glu_module.activation(x_up, x_gate)
        x = self._selective_qmm(x, down_proj, f"{prefix}.down_proj", loader, unique_ids, local_indices)
        return x.squeeze(-2)

    def _run_moe_selective_switchglu(self, h: mx.array, moe_module: nn.Module, layer_idx: int, pad_to: int = None) -> mx.array:
        """
        Replicates Qwen3MoeSparseMoeBlock.__call__ (gate -> softmax -> top-k
        -> switch_mlp -> combine with normalized top-k scores) exactly,
        except switch_mlp (a SwitchGLU) is computed via
        _selective_switch_glu instead of calling moe_module.switch_mlp
        directly -- see _selective_switch_glu's docstring for why. Does not
        handle moe_module.sharding_group (multi-device tensor-parallel MoE);
        that is out of scope for this single-device weight-streaming fix.
        """
        gate = getattr(moe_module, "gate", getattr(moe_module, "router", None))
        gates = gate(h)
        gates = mx.softmax(gates, axis=-1, precise=True)

        k = getattr(moe_module, "top_k", getattr(moe_module, "num_experts_per_tok", 2))
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if getattr(moe_module, "norm_topk_prob", False):
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        y = self._selective_switch_glu(h, inds, moe_module.switch_mlp, layer_idx, pad_to=pad_to)
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        return y

    def _run_moe_selective(self, h: mx.array, moe_module: nn.Module, layer_idx: int, pad_to: int = None) -> mx.array:
        """
        Replicates NemotronHMoE.__call__ (gate -> optional latent proj ->
        switch_mlp -> combine with gate scores -> optional latent unproj ->
        add shared experts) exactly, except switch_mlp is computed via
        _selective_switch_mlp instead of calling moe_module.switch_mlp
        directly -- see _selective_switch_mlp's docstring for why.
        """
        residuals = h
        gate = getattr(moe_module, "gate", getattr(moe_module, "router", None))
        inds, scores = gate(h)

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
        # PHASE 3: MoE ROUTING & EXPERT COMPUTE
        # ==========================================
        t_p3_0 = time.perf_counter()
        if hasattr(layer, "post_attention_layernorm"): h = layer.post_attention_layernorm(x)
        elif hasattr(layer, "norm_f"): h = layer.norm_f(x)
        else: h = x

        self._wait_for_layer(layer_idx)

        mlp_module = getattr(layer, "mlp", getattr(layer, "mixer", None))

        if mlp_module is not None and (hasattr(mlp_module, "gate") or hasattr(mlp_module, "router")):
            # mlp_module(h) (Qwen3MoeSparseMoeBlock.__call__ and friends) is a
            # complete, correct, self-contained forward pass, but it runs its
            # SwitchGLU/SwitchMLP experts via mx.gather_qmm against the
            # module's own fc1/fc2 or gate_proj/up_proj/down_proj parameters
            # directly -- and gather_qmm materializes the FULL
            # (num_experts, ...) weight/scale/bias tensor the moment any
            # gather touches it, regardless of how few of those experts the
            # gather actually needs (issue #4: confirmed via an isolated
            # repro gathering 2 of 128 experts still cost the full 359MB
            # tensor instead of the ~5.6MB those 2 experts' fair share would
            # be). Chunking the sequence (previously the only mitigation
            # here) bounds the TOKEN count per call but not this -- each
            # chunk still materializes every expert ANY of its tokens route
            # to, which is most of the model's experts on a real prompt, and
            # re-triggers the same Metal OOM this method's own prior patch
            # notes documented crashing on repeatedly.
            #
            # _run_moe_selective_switchglu bypasses this by reading only the
            # needed experts' rows directly from the safetensors file (via
            # SelectiveExpertLoader), the same fix already applied to
            # NemotronHMoE's switch_mlp (fc1/fc2) in execute_hybrid_block,
            # generalized here for Qwen3MoeSparseMoeBlock-style modules whose
            # switch_mlp is a SwitchGLU (three quantized sub-linears --
            # gate_proj/up_proj/down_proj -- instead of SwitchMLP's two).
            top_k = getattr(mlp_module, "top_k", getattr(mlp_module, "num_experts_per_tok", 2))
            chunk_size = 4
            seq_total = h.shape[1] if h.ndim > 1 else 1
            # Pad every call's expert-subset tensor to the same fixed size
            # (chunk_size * top_k, the worst-case distinct-expert count for
            # any chunk up to chunk_size tokens) so gather_qmm's input shape
            # never changes across calls -- without this, MLX recompiles a
            # fresh kernel for nearly every call since the real number of
            # distinct experts routed to varies per call (confirmed ~4x
            # slower end-to-end than an isolated same-shape benchmark
            # predicted, for the equivalent NemotronHMoE case).
            pad_to = chunk_size * top_k if top_k else None
            if seq_total <= chunk_size:
                mlp_out = self._run_moe_selective_switchglu(h, mlp_module, layer_idx, pad_to=pad_to)
            else:
                chunks = []
                for c0 in range(0, seq_total, chunk_size):
                    chunk_out = self._run_moe_selective_switchglu(h[:, c0:c0 + chunk_size, :], mlp_module, layer_idx, pad_to=pad_to)
                    mx.eval(chunk_out)
                    chunks.append(chunk_out)
                    mx.synchronize()
                mlp_out = mx.concatenate(chunks, axis=1)
            x = x + mlp_out
            mx.eval(x)
            mx.synchronize()
            prof.record_compute_interval(t_p3_0, time.perf_counter(), f"L{layer_idx}_p3_experts")

        mx.eval(x)
        mx.synchronize()
        self._maybe_evict(layer_idx, layer)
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
            if hasattr(mlp_module, "switch_mlp"):
                # Defensive: see _run_moe_selective_generic's docstring --
                # this should never trigger for a model PipeliningHook's own
                # MoE detection already catches (Qwen3-MoE, Nemotron-H), but
                # if it doesn't, mlp_module(h) here would hit issue #4's
                # gather_qmm full-materialization OOM a third way.
                top_k = getattr(mlp_module, "top_k", getattr(mlp_module, "num_experts_per_tok", 2))
                chunk_size = 4
                seq_total = h.shape[1] if h.ndim > 1 else 1
                pad_to = chunk_size * top_k if top_k else None
                if seq_total <= chunk_size:
                    mlp_out = self._run_moe_selective_generic(h, mlp_module, layer_idx, pad_to=pad_to)
                else:
                    chunks = []
                    for c0 in range(0, seq_total, chunk_size):
                        chunk_out = self._run_moe_selective_generic(h[:, c0:c0 + chunk_size, :], mlp_module, layer_idx, pad_to=pad_to)
                        mx.eval(chunk_out)
                        chunks.append(chunk_out)
                        mx.synchronize()
                    mlp_out = mx.concatenate(chunks, axis=1)
            else:
                mlp_out = mlp_module(h)
            x = x + mlp_out
            
        # Final layer sync
        mx.eval(x)
        mx.synchronize()
        prof.record_compute_interval(t_p3_0, time.perf_counter(), f"L{layer_idx}_p3_mlp")
        
        self._maybe_evict(layer_idx, layer)
        return x



    def _run_moe_selective_generic(self, h: mx.array, moe_module: nn.Module, layer_idx: int, pad_to: int = None) -> mx.array:
        """
        Defensive fallback for a MoE-shaped module (has a `switch_mlp`
        sub-module) reached through execute_dense_layer rather than
        execute_moe_layer or execute_hybrid_block -- only possible if
        PipeliningHook's own MoE detection (hasattr(mlp, "gate") or
        hasattr(mlp, "router"), in hooks.py) doesn't recognize this
        architecture's routing attribute and routes it to the dense
        strategy instead. No model has been found that actually exercises
        this path; it exists so an unrecognized MoE architecture degrades to
        a (slower, chunked) selective path instead of calling
        moe_module.switch_mlp's fused matmul directly and silently
        inheriting the gather_qmm full-tensor-materialization OOM (issue #4)
        a third way.

        Assumes the standard softmax -> top-k -> normalize -> weighted-sum
        combine pattern (Qwen3MoeSparseMoeBlock's shape). A model with
        genuinely different combine semantics (e.g. NemotronHMoE's
        latent-projection/shared-experts wrapping) needs its own dedicated
        path, as both already-identified architectures now have
        (_run_moe_selective_switchglu, _run_moe_selective) -- this is
        intentionally not a catch-all for arbitrary MoE semantics, only for
        the common routing shape, so a model whose combine logic differs
        will raise rather than silently compute the wrong thing.
        """
        gate = getattr(moe_module, "gate", getattr(moe_module, "router", None))
        if gate is None:
            raise RuntimeError(
                f"MoE module {type(moe_module).__name__!r} has a switch_mlp "
                "but no gate/router attribute -- cannot compute routing."
            )
        logits = gate(h)
        gates = mx.softmax(logits, axis=-1, precise=True)
        top_k = getattr(moe_module, "top_k", getattr(moe_module, "num_experts_per_tok", 2))
        inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if getattr(moe_module, "norm_topk_prob", True):
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        switch_mlp = moe_module.switch_mlp
        if hasattr(switch_mlp, "fc1") and hasattr(switch_mlp, "fc2"):
            y = self._selective_switch_mlp(h, inds, switch_mlp, layer_idx, pad_to=pad_to)
        elif hasattr(switch_mlp, "gate_proj") and hasattr(switch_mlp, "up_proj") and hasattr(switch_mlp, "down_proj"):
            y = self._selective_switch_glu(h, inds, switch_mlp, layer_idx, pad_to=pad_to)
        else:
            raise RuntimeError(
                f"Unrecognized switch_mlp shape on {type(moe_module).__name__!r}: "
                f"{type(switch_mlp).__name__!r} has neither fc1/fc2 nor "
                "gate_proj/up_proj/down_proj."
            )
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        return y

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

        self._maybe_evict(layer_idx, layer)
        return x
