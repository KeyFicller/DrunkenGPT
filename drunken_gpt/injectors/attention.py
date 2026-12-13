"""Custom Self-Attention backend registered into Transformers' ALL_ATTENTION_FUNCTIONS.

Implements four classic educational perturbations directly on Q, K, V:
1. Stochastic 1/x Sparse Attention Masking (with optional Attention Sink & Recent protection)
2. Per-Head vs Shared Random Sparsity
3. Attention Softmax Temperature (flattening attention weights -> blurred focus)
4. Attention Head Dropout (disabling entire attention heads)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .state import get_active_state

DRUNKEN_ATTN_NAME = "drunken_attn"


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def drunken_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in replacement for Transformers attention interface with white-box drunken controls."""
    state = get_active_state()
    num_kv_groups = getattr(module, "num_key_value_groups", 1)
    key_states = _repeat_kv(key, num_kv_groups)
    value_states = _repeat_kv(value, num_kv_groups)

    if scaling is None:
        scaling = 1.0 / math.sqrt(query.shape[-1])

    # Compute raw QK^T / sqrt(d)
    eff_scaling = scaling
    apply_layer = False
    if state is not None and state.is_active_in_phase():
        layer_idx = getattr(module, "layer_idx", 0)
        apply_layer = state.layer_in_range(
            layer_idx, state.config.attn_layer_start, state.config.attn_layer_end
        )
        if apply_layer and abs(state.config.attn_temperature - 1.0) > 1e-4:
            # Larger attn_temperature flattens softmax distribution (blurred focus)
            eff_scaling = scaling / state.config.attn_temperature

    # Upcast matmul scores to float32 for numerical stability on MPS/FP16
    attn_scores = torch.matmul(query.float(), key_states.float().transpose(2, 3)) * eff_scaling

    q_len = query.shape[-2]
    kv_len = key_states.shape[-2]

    # Apply causal mask (handle both explicit mask from HF and fallback causal mask for Prefill)
    if attention_mask is not None:
        mask_slice = attention_mask[:, :, :, :kv_len]
        attn_scores = attn_scores + mask_slice.float()
    elif q_len > 1:
        # Build standard causal upper-triangular mask if HF passed None
        causal = torch.triu(
            torch.full((q_len, kv_len), float("-inf"), device=attn_scores.device, dtype=torch.float32),
            diagonal=kv_len - q_len + 1,
        )
        attn_scores = attn_scores + causal[None, None, :, :]

    # --- Perturbation 1: Stochastic 1/x Sparse Attention Masking ---
    kept_ratio_actual = 1.0
    if state is not None and apply_layer and state.config.attn_keep_ratio < 0.999 and kv_len > 1:
        cfg = state.config
        bsz, num_heads = query.shape[0], query.shape[1]
        mask_heads = num_heads if cfg.attn_per_head_mask else 1

        # Draw random keep mask: True = keep, False = mask out
        rand_vals = state.rand_shape((bsz, mask_heads, 1, kv_len), device=attn_scores.device)
        keep_mask = rand_vals < cfg.attn_keep_ratio

        # Protect Attention Sink tokens (e.g., first 2 tokens including <bos>)
        if cfg.attn_protect_sink and cfg.attn_sink_tokens > 0:
            sink_end = min(cfg.attn_sink_tokens, kv_len)
            keep_mask[:, :, :, :sink_end] = True

        # Protect the most recent k tokens
        if cfg.attn_protect_recent > 0:
            recent_start = max(0, kv_len - cfg.attn_protect_recent)
            keep_mask[:, :, :, recent_start:] = True

        # Always allow each query token to attend to at least the newest available key
        # (prevents all -inf rows -> NaN softmax)
        if not keep_mask.any():
            keep_mask[:, :, :, -1] = True

        if not cfg.attn_per_head_mask:
            keep_mask = keep_mask.expand(bsz, num_heads, 1, kv_len)

        kept_ratio_actual = float(keep_mask.float().mean().item())
        state.probe.attn_kept_ratios.append(kept_ratio_actual)

        # Apply -inf to masked-out keys, while guaranteeing each query row has >= 1 finite score
        drunk_scores = attn_scores.masked_fill(~keep_mask, float("-inf"))
        all_masked = torch.isneginf(drunk_scores).all(dim=-1, keepdim=True)
        attn_scores = torch.where(all_masked, attn_scores, drunk_scores)

    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32)

    # Record lightweight attention entropy telemetry (last query position)
    if state is not None and apply_layer:
        last_w = attn_weights[:, :, -1, :].clamp(min=1e-12)
        ent = float(-(last_w * last_w.log()).sum(dim=-1).mean().item())
        if not math.isnan(ent) and not math.isinf(ent):
            state.probe.attn_entropies.append(ent)

    attn_output = torch.matmul(attn_weights.to(value_states.dtype), value_states)

    # --- Perturbation 2: Attention Head Dropout ---
    if state is not None and apply_layer and state.config.attn_head_dropout > 0.0:
        bsz, num_heads = attn_output.shape[0], attn_output.shape[1]
        head_keep = state.rand_shape((bsz, num_heads, 1, 1), device=attn_output.device) >= state.config.attn_head_dropout
        dropped = int((~head_keep).sum().item())
        state.probe.dropped_heads_count += dropped
        # Rescale surviving heads to preserve approximate output variance
        keep_prob = max(1.0 - state.config.attn_head_dropout, 0.1)
        attn_output = attn_output * head_keep.to(attn_output.dtype) / keep_prob

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


def register_drunken_attention() -> None:
    """Register drunken_attn into HuggingFace's global attention registry."""
    if DRUNKEN_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(DRUNKEN_ATTN_NAME, drunken_attention_forward)
