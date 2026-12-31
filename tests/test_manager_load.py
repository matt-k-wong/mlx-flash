"""
Regression test for FlashManager.load()'s model-path resolution.

`import mlx_lm.utils` inside load() bound the name `mlx_lm` in that
method's local scope (that's how `import a.b` works in Python), which
made `mlx_lm` local for the WHOLE method due to Python's static scoping
rules -- including the `mlx_lm.load` reference earlier in the same
method, well before this branch even runs. That raised
UnboundLocalError on every single call to load(), not just when an
HF-repo-id path actually needed resolving (see mlx-flash#8's note on
this). test_core_invariant.py's test_3_metal_memory_released_after_shutdown
already covers the crash via a real load() call against a local
directory; this test specifically exercises the previously-broken
HF-repo-id resolution branch itself.
"""

from unittest.mock import patch

import mlx_lm

from mlx_flash.config import FlashConfig
from mlx_flash.manager import FlashManager


def test_load_resolves_non_local_path_without_unbound_local_error(tmp_model_dir):
    real_model, real_tokenizer = mlx_lm.load(str(tmp_model_dir), lazy=True)

    manager = FlashManager(FlashConfig(enabled=True))
    # A path that doesn't exist locally forces the `if not
    # local_path.exists():` branch -- the one that imports mlx_lm.utils --
    # to actually run.
    fake_repo_id = "mlx-community/does-not-exist-on-disk"

    with patch("mlx_lm.load", return_value=(real_model, real_tokenizer)), \
         patch("mlx_lm.utils.hf_repo_to_path", return_value=tmp_model_dir) as mock_resolve:
        manager.load(fake_repo_id)  # must not raise UnboundLocalError

    mock_resolve.assert_called_once_with(fake_repo_id)
