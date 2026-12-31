from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm

from .config import FlashConfig
from .engine.engine import FlashEngine


class FlashManager:
    """
    Orchestrates the Flash Weight Streaming environment.
    """
    def __init__(self, config: FlashConfig | None = None):
        self.config = config or FlashConfig()
        self.model: Any = None
        self.tokenizer: Any = None

    def _check_spotlight_warning(self, model_path: Path):
        """Warn users if Spotlight indexing might degrade Flash performance, and auto-exclude."""
        # Auto-exclude model directory from Spotlight
        metadata_file = model_path / ".metadata_never_index"
        if not metadata_file.exists():
            try:
                metadata_file.touch()
                if getattr(self.config, 'debug', False):
                    print(f"[flash] Auto-excluded {model_path} from Spotlight indexing.")
            except Exception:
                pass
                
        flag_file = Path.home() / ".mlx_flash_spotlight_warned"
        if not flag_file.exists():
            print("\n[flash] ✨ Tip: macOS Spotlight indexing on large model files can cause severe lag and SSD contention.")
            print("[flash]        We've attempted to auto-exclude the model directory via a .metadata_never_index file.")
            print("[flash]        If you still experience lag, explicitly add your models directory to:")
            print("[flash]        System Settings -> Siri & Spotlight -> Spotlight Privacy\n")
            import contextlib
            with contextlib.suppress(Exception):
                flag_file.touch()

    def _check_battery_warning(self):
        """Warn users if they are running heavy IO workloads on battery power."""
        import subprocess
        import sys
        flag_file = Path.home() / ".mlx_flash_battery_warned"
        if not flag_file.exists() and sys.platform == "darwin":
            try:
                out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=1).stdout
                if "Now drawing from 'Battery Power'" in out or "Battery Power" in out:
                    print("\n[flash] ⚠️  Warning: You are currently running on Battery Power.")
                    print("[flash]     Flash Weight Streaming reads enormous amounts of data from the SSD.")
                    print("[flash]     This will drain your Macbook's battery very quickly and may cause thermal throttling.")
                    print("[flash]     For maximum performance, connect to AC power.\n")
                    flag_file.touch()
            except Exception:
                pass

    def _apply_wired_limit(self):
        """Set Metal wired memory limit based on RAM budget."""
        limit_bytes = int(self.config.ram_budget_gb * 1024 * 1024 * 1024)
        setter = getattr(mx, "set_wired_limit", None)
        if setter is None:
            setter = getattr(getattr(mx, "metal", None), "set_wired_limit", None)
        if setter is not None:
            setter(limit_bytes)
            if self.config.debug:
                print(f"[flash] Metal wired limit set to {self.config.ram_budget_gb:.1f} GB")

    def load(self, model_path: str | Path) -> tuple[FlashEngine, Any]:
        """
        Load a model in lazy mode and wrap it for Flash execution.
        """
        self.config.validate()
        path = Path(model_path)

        # User Experience Warnings
        self._check_spotlight_warning(path)
        self._check_battery_warning()

        # 1. Set Metal wired limit BEFORE loading weights
        self._apply_wired_limit()

        # 1.5 Start Telemetry Bridge for flash-monitor (opt-in)
        self._telemetry_bridge = None
        if self.config.monitor_queue is not None or self.config.debug:
            from .monitor import start_telemetry
            self._telemetry_bridge = start_telemetry(self.config)

        # 2. Native lazy load: weights are lazy mmap-backed MLX arrays.
        # Avoid recursion if mlx_lm is monkey-patched
        try:
            from .integration.lmstudio import _ORIGINAL_LOAD
            loader = _ORIGINAL_LOAD or mlx_lm.load
        except (ImportError, AttributeError):
            loader = mlx_lm.load

        model, self.tokenizer = loader(str(path), lazy=True)[:2]  # type: ignore

        # 3. Wrap in Flash execution engine.
        # FlashEngine uses holistic patching (StreamingProxy around the model's
        # own layers) — verified to match plain mlx_lm output exactly on real
        # models. Do NOT swap in FlashLLM here: its manual forward loop
        # diverges on real architectures (see INTERNAL_NOTES.md).
        self.model = FlashEngine(model, self.tokenizer, self.config, model_path=path)

        try:
            from .safetensors_mmap import SafetensorsMmapCache
            # `path` here is whatever was passed into mlx_lm.load() above --
            # for a HuggingFace repo id (e.g. "mlx-community/some-model")
            # rather than an existing local directory, that's the raw repo
            # id string, NOT the resolved local snapshot directory where the
            # .safetensors files actually live. `loader(str(path), ...)`
            # above resolves this internally (mlx_lm.load's own model-path
            # resolution), but SafetensorsMmapCache(path) was never given
            # that resolution, so Path(path).glob("*.safetensors") silently
            # matches nothing and builds an empty weight index. Any code
            # that depends on that index (eviction, prefetch) then runs with
            # no effect and no error. Resolve the same way mlx_lm.load()
            # does before constructing the cache.
            local_path = path
            if not local_path.exists():
                try:
                    # NOT `import mlx_lm.utils` -- that binds the name
                    # `mlx_lm` in this function's local scope (that's how
                    # `import a.b` works), which makes Python treat `mlx_lm`
                    # as local for the WHOLE function due to its static
                    # scoping rules -- including the `mlx_lm.load` reference
                    # earlier in this same method, well before this branch
                    # even runs. That raised UnboundLocalError on every
                    # call, not just when this branch's path resolution was
                    # needed. Importing the submodule under its own alias
                    # avoids rebinding `mlx_lm` at all.
                    from mlx_lm import utils as _mlx_lm_utils
                    local_path = _mlx_lm_utils.hf_repo_to_path(str(path))
                except Exception:
                    local_path = path
            self.model.mmap_cache = SafetensorsMmapCache(local_path)
        except Exception as e:
            if self.config.debug:
                print(f"[flash] Warning: Failed to initialize SafetensorsMmapCache: {e}")

        if self.config.debug:
            import mlx.utils
            n_params = sum(v.size for _, v in mlx.utils.tree_flatten(model.parameters()))  # type: ignore
            print(f"[flash] Loaded {path.name}: {n_params/1e9:.1f}B params, lazy (0 Metal RAM)")

        return self.model, self.tokenizer

    def shutdown(self):
        """
        Release Metal resources and stop background telemetry.
        """
        import contextlib
        if hasattr(self, "_telemetry_bridge") and self._telemetry_bridge:
            with contextlib.suppress(Exception):
                self._telemetry_bridge.stop()
            self._telemetry_bridge = None
        # 2. Restore Metal wired limit to 0 (default).
        # If the monkey-patch is active, mx.metal.set_wired_limit may be a
        # no-op lambda.  Use the saved original when available.
        with contextlib.suppress(AttributeError, Exception):
            fallback_setter = getattr(mx, "set_wired_limit", None) or getattr(
                getattr(mx, "metal", None), "set_wired_limit", None
            )
            try:
                from .integration.lmstudio import _ORIGINAL_SET_WIRED_LIMIT
                setter = _ORIGINAL_SET_WIRED_LIMIT or fallback_setter
            except ImportError:
                setter = fallback_setter
            if setter is not None:
                setter(0)

        if self.model is not None and hasattr(self.model, 'mmap_cache') and self.model.mmap_cache:
            import contextlib
            with contextlib.suppress(Exception):
                self.model.mmap_cache.shutdown()
        self.model = None
        self.tokenizer = None
        
        # 4. Clear Metal cache

__all__ = ["FlashManager"]
