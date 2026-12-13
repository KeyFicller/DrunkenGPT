"""DrunkenCache: Educational subclass of HuggingFace DynamicCache.

Demonstrates how LLM inference engines store, update, corrupt, and evict KV Cache
tensors of shape [batch_size, num_kv_heads, seq_len, head_dim], including the
difference between pure FIFO sliding-window eviction and Sink-preserving eviction
(StreamingLLM).
"""

from __future__ import annotations

import torch
from transformers import DynamicCache

from .injectors.state import DrunkRuntimeState


class DrunkenCache(DynamicCache):
    """DynamicCache with optional KV eviction (FIFO vs StreamingLLM) and cumulative KV noise."""

    def __init__(self, state: DrunkRuntimeState):
        super().__init__()
        self.state = state
        self.evicted_tokens_total: int = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Standard DynamicCache update appends new [B, H_kv, q_len, D] to cached sequence
        keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)

        cfg = self.state.config
        if self.state.is_active_in_phase():
            # 1. Cumulative KV Noise (gentle signal-relative drift over decode steps)
            if cfg.kv_noise_std > 0.0 and keys.shape[-2] > 1:
                # Perturb historical cached entries gently (scaled by tensor std and 0.15 per-step factor)
                k_hist = keys[:, :, :-1, :]
                v_hist = values[:, :, :-1, :]
                k_scale = k_hist.detach().float().std().clamp(min=1e-4).to(keys.dtype)
                v_scale = v_hist.detach().float().std().clamp(min=1e-4).to(values.dtype)
                step_factor = cfg.kv_noise_std * 0.15
                k_noise = self.state.randn_like(k_hist) * (step_factor * k_scale)
                v_noise = self.state.randn_like(v_hist) * (step_factor * v_scale)
                keys = torch.cat([k_hist + k_noise, keys[:, :, -1:, :]], dim=-2)
                values = torch.cat([v_hist + v_noise, values[:, :, -1:, :]], dim=-2)
                self.layers[layer_idx].keys = keys
                self.layers[layer_idx].values = values

            # 2. KV Cache Eviction (amnesia / FIFO vs StreamingLLM sink comparison)
            if cfg.kv_max_len > 0 and keys.shape[-2] > cfg.kv_max_len:
                seq_len = keys.shape[-2]
                overflow = seq_len - cfg.kv_max_len
                if cfg.kv_protect_sink and cfg.kv_sink_tokens > 0 and cfg.kv_sink_tokens < cfg.kv_max_len:
                    sink = cfg.kv_sink_tokens
                    recent = cfg.kv_max_len - sink
                    keys = torch.cat([keys[:, :, :sink, :], keys[:, :, -recent:, :]], dim=-2)
                    values = torch.cat([values[:, :, :sink, :], values[:, :, -recent:, :]], dim=-2)
                else:
                    # Pure FIFO sliding window: drops the oldest tokens (including <bos> sink!)
                    keys = keys[:, :, -cfg.kv_max_len :, :]
                    values = values[:, :, -cfg.kv_max_len :, :]

                self.layers[layer_idx].keys = keys
                self.layers[layer_idx].values = values

                # Track eviction count once per step (using layer 0)
                if layer_idx == 0:
                    self.evicted_tokens_total += overflow

        if layer_idx == 0:
            self.state.probe.kv_seq_len = int(keys.shape[-2])
            self.state.probe.kv_evicted_total = self.evicted_tokens_total

        return keys, values
