"""Transformers 4.57 / 5.x safe KV-cache adapters, read-only cache views, and RoPE helpers.

Key guarantees:
  1. Works uniformly across ``transformers==4.57.x`` (``DynamicCache.key_cache/value_cache``),
     ``transformers>=5.x`` (``DynamicCache.layers[i].keys/values``), and lightweight mock caches.
  2. ``ReadOnlyCacheView`` prevents ``Qwen3VLTextAttention.forward`` from mutating the real
     KV cache during counterfactual blind forward passes (used by M2 ``causal_delta`` and M5 VCD).
  3. ``rotate_keys_by_positions`` uses exact ``fp32`` arithmetic via the model's native
     ``rotary_emb`` so StreamingLLM Pre-RoPE shifting (M3) and in-place image Key refresh (M4B)
     incur zero ``bf16`` cumulative drift.
"""

from __future__ import annotations

from typing import Any


# --------------------------------------------------------------------------- Cache read/write adapters

def cache_num_layers(cache: Any) -> int:
    """Return number of populated layers in a HF DynamicCache or mock cache."""
    if cache is None:
        return 0
    if hasattr(cache, "layers") and isinstance(cache.layers, (list, tuple)):
        return len(cache.layers)
    if hasattr(cache, "key_cache") and isinstance(cache.key_cache, (list, tuple)):
        return len(cache.key_cache)
    if isinstance(cache, (list, tuple)):
        return len(cache)
    return len(cache)


def get_layer_kv(cache: Any, layer_idx: int) -> tuple[Any, Any]:
    """Read ``(key_states, value_states)`` for ``layer_idx`` without mutating the cache."""
    if hasattr(cache, "layers") and isinstance(cache.layers, (list, tuple)):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache") and isinstance(cache.key_cache, (list, tuple)):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    return cache[layer_idx]


def set_layer_kv(cache: Any, layer_idx: int, keys: Any, values: Any) -> None:
    """Write ``(keys, values)`` back to ``layer_idx`` in-place."""
    if hasattr(cache, "layers") and isinstance(cache.layers, (list, tuple)):
        layer = cache.layers[layer_idx]
        layer.keys = keys
        layer.values = values
        return
    if hasattr(cache, "key_cache") and isinstance(cache.key_cache, (list, tuple)):
        cache.key_cache[layer_idx] = keys
        cache.value_cache[layer_idx] = values
        return
    if isinstance(cache, list):
        cache[layer_idx] = (keys, values)
        return
    raise TypeError(f"cannot mutate KV cache of type {type(cache).__name__}")


def cache_seq_len(cache: Any, layer_idx: int = 0) -> int:
    """Return current cached sequence length."""
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        try:
            return int(cache.get_seq_length(layer_idx))
        except TypeError:
            return int(cache.get_seq_length())
    if cache_num_layers(cache) == 0:
        return 0
    k, _ = get_layer_kv(cache, layer_idx)
    return 0 if k is None else int(k.shape[-2])


def evict_cache_index(cache: Any, drop_idx: int) -> None:
    """Remove a single sequence slot ``drop_idx`` from every layer of ``cache`` in-place."""
    import torch

    n_layers = cache_num_layers(cache)
    for lid in range(n_layers):
        k, v = get_layer_kv(cache, lid)
        if k is None or v is None:
            continue
        seq_len = int(k.shape[-2])
        if drop_idx < 0 or drop_idx >= seq_len:
            continue
        new_k = torch.cat([k[:, :, :drop_idx, :], k[:, :, drop_idx + 1 :, :]], dim=-2)
        new_v = torch.cat([v[:, :, :drop_idx, :], v[:, :, drop_idx + 1 :, :]], dim=-2)
        set_layer_kv(cache, lid, new_k, new_v)
    if hasattr(cache, "_seen_tokens") and isinstance(cache._seen_tokens, int) and cache._seen_tokens > 0:
        cache._seen_tokens -= 1


# --------------------------------------------------------------------------- Read-only KV view

def _make_readonly_cache_view_class():
    """Build ``ReadOnlyCacheView`` subclassing HF ``Cache`` when transformers is installed."""
    try:
        from transformers.cache_utils import Cache as _BaseCache
    except Exception:  # noqa: BLE001
        _BaseCache = object

    class _ReadOnlyCacheView(_BaseCache):
        """Non-mutating slice view over an existing KV cache for blind counterfactual passes.

        ``Qwen3VLTextAttention.forward`` unconditionally calls ``cache.update(...)`` whenever
        ``cache is not None`` (even when ``use_cache=False``). Passing a ``ReadOnlyCacheView``
        returns concatenated ``(K, V)`` for the current forward pass without modifying the
        underlying ``base_cache``.
        """

        def __init__(self, base_cache: Any, visible_len: int | None = None) -> None:
            # Deliberately do NOT call _BaseCache.__init__ with layers to avoid extra state.
            self._base = base_cache
            self._visible_len = (
                int(visible_len) if visible_len is not None else cache_seq_len(base_cache)
            )

        @property
        def is_compileable(self) -> bool:
            # HF Cache exposes a read-only property backed by its own layers.
            # This view owns no layers and concatenates a dynamic prefix on each update.
            return False

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self._visible_len

        def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
            return None

        def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
            return self._visible_len

        def get_mask_sizes(self, cache_position: Any, layer_idx: int = 0) -> tuple[int, int]:
            query_length = int(cache_position.shape[0])
            return self._visible_len + query_length, 0

        def __len__(self) -> int:
            return cache_num_layers(self._base)

        def __getitem__(self, layer_idx: int) -> tuple[Any, Any]:
            k, v = get_layer_kv(self._base, layer_idx)
            return k[:, :, : self._visible_len, :], v[:, :, : self._visible_len, :]

        def update(
            self,
            key_states: Any,
            value_states: Any,
            layer_idx: int,
            cache_kwargs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> tuple[Any, Any]:
            import torch

            base_k, base_v = get_layer_kv(self._base, layer_idx)
            if base_k is None or self._visible_len == 0:
                return key_states, value_states
            k_cat = torch.cat([base_k[:, :, : self._visible_len, :], key_states], dim=-2)
            v_cat = torch.cat([base_v[:, :, : self._visible_len, :], value_states], dim=-2)
            return k_cat, v_cat

    _ReadOnlyCacheView.__name__ = "ReadOnlyCacheView"
    return _ReadOnlyCacheView


_READONLY_CLS: type | None = None


def make_readonly_cache_view(base_cache: Any, visible_len: int | None = None) -> Any:
    """Create a non-mutating KV cache view exposing ``[0 : visible_len)`` of ``base_cache``."""
    global _READONLY_CLS
    if _READONLY_CLS is None:
        _READONLY_CLS = _make_readonly_cache_view_class()
    return _READONLY_CLS(base_cache, visible_len=visible_len)


# --------------------------------------------------------------------------- RoPE math helpers

def rotate_half(x: Any) -> Any:
    """Rotates half the hidden dims of the input (identical to Qwen3-VL)."""
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_to_keys_fp32(keys: Any, cos: Any, sin: Any, unsqueeze_dim: int = 1) -> Any:
    """Rotate ``keys`` of shape ``(B, H_kv, S, D)`` in ``fp32`` and cast back to ``keys.dtype``."""
    orig_dtype = keys.dtype
    k = keys.float()
    c = cos.unsqueeze(unsqueeze_dim).float()
    s = sin.unsqueeze(unsqueeze_dim).float()
    out = (k * c) + (rotate_half(k) * s)
    return out.to(orig_dtype)


def compute_rotary_cos_sin(rotary_emb: Any, reference_tensor: Any, position_ids_3d: Any) -> tuple[Any, Any]:
    """Compute ``(cos, sin)`` in ``fp32`` from ``rotary_emb`` for MRoPE ``position_ids_3d`` ``(3, B, S)``."""
    import torch

    # Compute in fp32 to avoid bf16 rounding drift across repeated rotations.
    dummy = torch.empty((1, 1), dtype=torch.float32, device=reference_tensor.device)
    cos, sin = rotary_emb(dummy, position_ids_3d.to(device=reference_tensor.device))
    return cos.float(), sin.float()


def rotate_keys_with_mrope(
    rotary_emb: Any,
    keys: Any,
    position_ids_3d: Any,
) -> Any:
    """Apply MRoPE rotation for ``position_ids_3d`` ``(3, 1, S)`` to ``keys`` ``(1, H_kv, S, D)``."""
    cos, sin = compute_rotary_cos_sin(rotary_emb, keys, position_ids_3d)
    return apply_rope_to_keys_fp32(keys, cos, sin, unsqueeze_dim=1)


def make_3axis_mrope_positions(
    pos_t: float,
    pos_h: float,
    pos_w: float,
    *,
    as_float: bool = True,
    device: Any = None,
) -> Any:
    """Construct a single-step ``(3, 1, 1)`` MRoPE position tensor with independent T/H/W coordinates."""
    import torch

    dtype = torch.float32 if as_float else torch.long
    vals = [pos_t, pos_h, pos_w] if as_float else [int(round(pos_t)), int(round(pos_h)), int(round(pos_w))]
    return torch.tensor(vals, dtype=dtype, device=device).view(3, 1, 1)


def make_contiguous_1d_mrope_positions(
    start_pos: float,
    length: int,
    *,
    step: float = 1.0,
    as_float: bool = False,
    device: Any = None,
) -> Any:
    """Construct ``(3, 1, length)`` 1D MRoPE positions ``start_pos + step * arange(length)``."""
    import torch

    if as_float or step != 1.0 or float(start_pos) != int(start_pos):
        seq = float(start_pos) + torch.arange(length, dtype=torch.float32, device=device) * float(step)
    else:
        seq = torch.arange(int(start_pos), int(start_pos) + length, dtype=torch.long, device=device)
    return seq.view(1, 1, -1).expand(3, 1, -1).clone()
