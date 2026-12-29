import json
import mmap
import re
import struct
from pathlib import Path

import numpy as np
import mlx.core as mx

# (numpy dtype to read raw bytes as, mx dtype to bit-reinterpret into via
# mx.view -- None when the numpy dtype is already the correct target, e.g.
# the packed uint32 container for 4-bit-quantized weights).
_DTYPE_MAP = {
    "F64": (np.float64, None),
    "F32": (np.float32, None),
    "F16": (np.float16, None),
    "BF16": (np.uint16, mx.bfloat16),
    "I64": (np.int64, None),
    "I32": (np.int32, None),
    "I16": (np.int16, None),
    "I8": (np.int8, None),
    "U64": (np.uint64, None),
    "U32": (np.uint32, None),
    "U16": (np.uint16, None),
    "U8": (np.uint8, None),
    "BOOL": (np.bool_, None),
}


class SelectiveExpertLoader:
    """
    Reads individual expert rows of a fused (num_experts, ...) MoE weight
    tensor directly from its safetensors file by byte offset, instead of
    going through mx.load()'s lazy, whole-tensor array.

    Why this exists: mx.gather_qmm's lazy evaluation graph materializes its
    full weight/scale/bias inputs the moment any gather touches them, even
    when the gather only needs a handful of the num_experts rows -- this is
    confirmed empirically (see mlx-flash issue #4): gathering 2 of 128
    experts via gather_qmm against a lazy, mmap-backed array still costs the
    full tensor's bytes. Chunking tokens or evicting between layers doesn't
    avoid this, because the cost is paid again on every touch, regardless of
    how few experts that touch actually needs.

    The only way to avoid it is to never let MLX's lazy loader construct the
    full tensor at all: read just the needed rows' raw bytes ourselves, and
    hand gather_qmm a tensor that IS just those rows, with expert ids
    remapped to a local 0..k-1 index space for that smaller tensor.
    """

    def __init__(self, snapshot_dir):
        self.snapshot_dir = Path(snapshot_dir)
        self._locations = {}  # tensor_name -> {file, abs_start, abs_end, dtype, row_shape, per_row_bytes}
        self._mmaps = {}      # file path (str) -> open mmap.mmap
        self._cache = {}      # (tensor_name, expert_id) -> mx.array, one expert's row
        self._cache_order = []
        self._cache_limit = 1024
        self._moe_prefixes = None
        self._build_index()

    def _build_index(self):
        for sf in sorted(self.snapshot_dir.glob("*.safetensors")):
            with open(sf, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len).decode("utf-8"))
            data_start = 8 + header_len
            for key, info in header.items():
                if key == "__metadata__":
                    continue
                dtype_name = info.get("dtype")
                if dtype_name not in _DTYPE_MAP:
                    continue
                shape = info["shape"]
                if len(shape) < 2:
                    # Not a (num_experts, ...) fused tensor -- nothing to
                    # slice per-expert here.
                    continue
                offsets = info["data_offsets"]
                row_shape = shape[1:]
                per_row_elems = 1
                for d in row_shape:
                    per_row_elems *= d
                np_dtype, _ = _DTYPE_MAP[dtype_name]
                per_row_bytes = per_row_elems * np.dtype(np_dtype).itemsize
                self._locations[key] = {
                    "file": str(sf),
                    "abs_start": data_start + offsets[0],
                    "abs_end": data_start + offsets[1],
                    "dtype": dtype_name,
                    "row_shape": row_shape,
                    "per_row_bytes": per_row_bytes,
                    "num_rows": shape[0],
                }

    def has(self, tensor_name: str) -> bool:
        return tensor_name in self._locations

    def get_moe_prefix(self, layer_idx: int) -> str:
        """Finds the safetensors key prefix for this layer's switch_mlp
        (e.g. 'backbone.layers.36.mixer.switch_mlp', or
        'model.layers.5.mlp.switch_mlp' for a Qwen3-MoE-style model) by
        scanning the tensor names this loader already indexed for a
        '.switch_mlp.' path segment, rather than hardcoding a
        model-specific naming scheme or the names of the weights beneath it
        (fc1/fc2 for NemotronHMoE's SwitchMLP vs gate_proj/up_proj/down_proj
        for Qwen3MoeSparseMoeBlock's SwitchGLU)."""
        if self._moe_prefixes is None:
            self._moe_prefixes = {}
            layer_regex = re.compile(r"\b(?:layers|h|blocks)\.(\d+)\..*\.switch_mlp$")
            marker = ".switch_mlp."
            for key in self._locations:
                idx = key.find(marker)
                if idx == -1:
                    continue
                prefix = key[: idx + len(marker) - 1]
                m = layer_regex.search(prefix)
                if m:
                    self._moe_prefixes[int(m.group(1))] = prefix
        prefix = self._moe_prefixes.get(layer_idx)
        if prefix is None:
            raise RuntimeError(f"No switch_mlp weight key found for layer {layer_idx}")
        return prefix

    def _get_mmap(self, file_path: str):
        mm = self._mmaps.get(file_path)
        if mm is None:
            f = open(file_path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[file_path] = mm
        return mm

    def _load_one_row(self, tensor_name: str, expert_id: int):
        cache_key = (tensor_name, expert_id)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        loc = self._locations[tensor_name]
        if not (0 <= expert_id < loc["num_rows"]):
            raise IndexError(
                f"expert_id {expert_id} out of range for {tensor_name} "
                f"(num_rows={loc['num_rows']})"
            )
        mm = self._get_mmap(loc["file"])
        start = loc["abs_start"] + expert_id * loc["per_row_bytes"]
        end = start + loc["per_row_bytes"]
        buf = mm[start:end]
        np_dtype, mx_target = _DTYPE_MAP[loc["dtype"]]
        arr = np.frombuffer(buf, dtype=np_dtype).reshape(loc["row_shape"])
        m = mx.array(arr)
        if mx_target is not None:
            m = mx.view(m, mx_target)

        self._cache[cache_key] = m
        self._cache_order.append(cache_key)
        if len(self._cache_order) > self._cache_limit:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return m

    def get_expert_rows(self, tensor_name: str, expert_ids):
        """
        Returns an mx.array of shape (len(expert_ids), *row_shape) holding
        just those experts' rows for `tensor_name` -- never constructs or
        evaluates the full (num_rows, *row_shape) tensor.
        """
        rows = [self._load_one_row(tensor_name, int(e)) for e in expert_ids]
        return mx.stack(rows, axis=0)

    def close(self):
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()
