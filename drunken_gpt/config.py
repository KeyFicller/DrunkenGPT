"""Configuration schema, intensity scaling, and educational presets for DrunkenYourGPT."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class DrunkConfig(BaseModel):
    """Unified configuration for white-box architectural & inference perturbations."""

    # --- Global / Scope ---
    phase_mode: Literal["both", "prefill_only", "decode_only"] = Field(
        default="both",
        description="Which inference phase receives perturbations: both, prefill_only, or decode_only.",
    )
    seed: int | None = Field(default=42, description="Random seed for reproducible Sober vs Drunk comparisons.")

    # --- Architecture 1: Embedding ---
    embedding_noise_std: float = Field(default=0.0, ge=0.0, le=1.0, description="Gaussian noise std added to token embeddings.")

    # --- Architecture 2: RoPE Positional Encoding ---
    rope_jitter_std: float = Field(default=0.0, ge=0.0, le=5.0, description="Perturbation scale on RoPE cos/sin phase angles.")

    # --- Architecture 3: Self-Attention ---
    attn_keep_ratio: float = Field(
        default=1.0,
        ge=0.05,
        le=1.0,
        description="Fraction (1/x) of key/value tokens randomly kept during self-attention.",
    )
    attn_protect_sink: bool = Field(
        default=True,
        description="Protect the first few Attention Sink tokens (<bos>/prompt start) from random masking.",
    )
    attn_sink_tokens: int = Field(default=2, ge=0, le=16, description="Number of initial tokens treated as Attention Sinks.")
    attn_protect_recent: int = Field(default=4, ge=0, le=32, description="Number of most recent tokens protected from masking.")
    attn_per_head_mask: bool = Field(
        default=True,
        description="Generate independent random sparse masks per attention head (True) or share one mask (False).",
    )
    attn_temperature: float = Field(
        default=1.0,
        ge=0.2,
        le=5.0,
        description="Multiplier on attention scaling denominator (>1 flattens softmax distribution).",
    )
    attn_head_dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=0.9,
        description="Probability of dropping an entire attention head output.",
    )
    attn_layer_start: float = Field(default=0.0, ge=0.0, le=1.0, description="Normalized start layer index [0, 1].")
    attn_layer_end: float = Field(default=1.0, ge=0.0, le=1.0, description="Normalized end layer index [0, 1].")

    # --- Architecture 4: Residual Stream / Layer Skipping ---
    layer_skip_prob: float = Field(
        default=0.0,
        ge=0.0,
        le=0.8,
        description="Probability of skipping a Transformer decoder layer entirely (residual bypass).",
    )
    skip_layer_start: float = Field(default=0.2, ge=0.0, le=1.0)
    skip_layer_end: float = Field(default=0.85, ge=0.0, le=1.0)

    # --- Architecture 5: FFN / MLP ---
    ffn_dropout: float = Field(default=0.0, ge=0.0, le=0.8, description="Random neuron dropout on MLP output.")
    ffn_noise_std: float = Field(default=0.0, ge=0.0, le=1.0, description="Gaussian noise std added to MLP output.")

    # --- Inference Framework 1: KV Cache ---
    kv_max_len: int = Field(
        default=0,
        ge=0,
        le=2048,
        description="Max KV cache length (0 = unlimited). Triggers eviction when exceeded.",
    )
    kv_protect_sink: bool = Field(
        default=True,
        description="Keep initial Attention Sink tokens during KV eviction (StreamingLLM style).",
    )
    kv_sink_tokens: int = Field(default=4, ge=0, le=16)
    kv_noise_std: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description="Cumulative Gaussian noise injected into cached K/V states on each decode step.",
    )

    # --- Inference Framework 2: Sampling Pipeline ---
    temperature: float = Field(default=0.7, ge=0.05, le=3.0)
    top_k: int = Field(default=50, ge=0, le=200)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    repetition_penalty: float = Field(
        default=1.05,
        ge=0.6,
        le=2.0,
        description="<1.0 encourages drunken looping; >1.0 penalizes repetition.",
    )
    logits_noise_std: float = Field(default=0.0, ge=0.0, le=5.0, description="Gaussian noise added directly to next-token logits.")

    def is_sober(self) -> bool:
        """Check whether all white-box perturbations are disabled."""
        return (
            self.embedding_noise_std == 0.0
            and self.rope_jitter_std == 0.0
            and self.attn_keep_ratio >= 0.999
            and abs(self.attn_temperature - 1.0) < 1e-4
            and self.attn_head_dropout == 0.0
            and self.layer_skip_prob == 0.0
            and self.ffn_dropout == 0.0
            and self.ffn_noise_std == 0.0
            and self.kv_max_len == 0
            and self.kv_noise_std == 0.0
            and self.logits_noise_std == 0.0
        )

    def scaled(self, intensity: float) -> "DrunkConfig":
        """Return a copy of this config with active perturbations scaled by `intensity`.

        - intensity == 0.0 returns a sober baseline.
        - intensity == 1.0 returns this config unchanged.
        - intensity > 1.0 amplifies active perturbations ("Another Drink").
        """
        factor = max(0.0, float(intensity))
        if factor == 0.0:
            return DrunkConfig(seed=self.seed)

        data = self.model_dump()
        data["embedding_noise_std"] = round(_clamp(self.embedding_noise_std * factor, 0.0, 1.0), 4)
        data["rope_jitter_std"] = round(_clamp(self.rope_jitter_std * factor, 0.0, 5.0), 4)
        data["attn_keep_ratio"] = round(_clamp(1.0 - (1.0 - self.attn_keep_ratio) * factor, 0.2, 1.0), 4)
        data["attn_temperature"] = round(_clamp(1.0 + (self.attn_temperature - 1.0) * factor, 0.2, 5.0), 4)
        data["attn_head_dropout"] = round(_clamp(self.attn_head_dropout * factor, 0.0, 0.9), 4)
        data["layer_skip_prob"] = round(_clamp(self.layer_skip_prob * factor, 0.0, 0.8), 4)
        data["ffn_dropout"] = round(_clamp(self.ffn_dropout * factor, 0.0, 0.8), 4)
        data["ffn_noise_std"] = round(_clamp(self.ffn_noise_std * factor, 0.0, 1.0), 4)
        data["kv_noise_std"] = round(_clamp(self.kv_noise_std * factor, 0.0, 0.5), 4)
        if self.kv_max_len > 0:
            data["kv_max_len"] = int(_clamp(round(self.kv_max_len / max(factor, 0.25)), 8, 2048))
        data["temperature"] = round(_clamp(0.7 + (self.temperature - 0.7) * factor, 0.05, 3.0), 4)
        data["repetition_penalty"] = round(_clamp(1.05 + (self.repetition_penalty - 1.05) * factor, 0.6, 2.0), 4)
        data["logits_noise_std"] = round(_clamp(self.logits_noise_std * factor, 0.0, 5.0), 4)
        return DrunkConfig(**data)


class PresetRecipe(BaseModel):
    id: str
    name: str
    category: Literal["architecture", "inference", "cocktail"]
    badge: str
    summary: str
    lesson: str
    recommended_prompt: str
    config: DrunkConfig


PRESETS: list[PresetRecipe] = [
    PresetRecipe(
        id="attn_sparse_mid",
        name="Scattered Attention 1/3 (Mid-Deep)",
        category="architecture",
        badge="Self-Attention",
        summary="Mid-to-deep self-attention randomly attends to only 1/3 of historical KV tokens (protecting Sink & recent 4 tokens).",
        lesson="Demonstrates Transformer layer specialization and stochastic sparse attention: preserving shallow layers and Attention Sinks keeps grammar fluent while loosening long-range constraints.",
        recommended_prompt="Explain in three sentences why the sky is blue, and mention a different fruit in every sentence.",
        config=DrunkConfig(
            attn_keep_ratio=0.55,
            attn_protect_sink=True,
            attn_protect_recent=6,
            attn_per_head_mask=True,
            attn_layer_start=0.4,
            attn_layer_end=1.0,
        ),
    ),
    PresetRecipe(
        id="attn_no_sink",
        name="Unplug Attention Sink (Blackout Vodka)",
        category="architecture",
        badge="Attention Sink",
        summary="Same sparse attention, but disables protection on initial <bos>/Sink tokens.",
        lesson="Reproduces the core Attention Sink finding: modern LLMs rely heavily on initial tokens to absorb excess softmax probability mass. Masking them causes rapid output collapse.",
        recommended_prompt="Briefly explain how self-attention works in a Transformer model.",
        config=DrunkConfig(
            attn_keep_ratio=0.35,
            attn_protect_sink=False,
            attn_sink_tokens=0,
            attn_protect_recent=2,
            attn_per_head_mask=False,
            attn_layer_start=0.0,
            attn_layer_end=1.0,
        ),
    ),
    PresetRecipe(
        id="attn_blur",
        name="Blurred Focus (Softmax Temperature)",
        category="architecture",
        badge="Attention Softmax",
        summary="Scales the QK^T/sqrt(d) denominator by 2.4x to flatten attention weight distributions.",
        lesson="Illustrates why scaled dot-product attention divides by sqrt(d_k): overly flat attention distributions prevent the model from isolating key facts.",
        recommended_prompt="Alice has 5 apples, gives 2 to Bob, and buys 3 oranges. How many apples does Alice have left?",
        config=DrunkConfig(
            attn_temperature=1.45,
            attn_layer_start=0.3,
            attn_layer_end=1.0,
        ),
    ),
    PresetRecipe(
        id="rope_jitter",
        name="Disoriented Time-Space (RoPE Jitter)",
        category="architecture",
        badge="RoPE",
        summary="Injects random phase jitter into RoPE cos/sin rotary positional embeddings.",
        lesson="Self-attention is permutation-equivariant without positional encoding. Perturbing RoPE phases scrambles relative distance and subject-object order.",
        recommended_prompt="Reverse this sentence and state who chased whom: The black cat chased the white dog in the rain.",
        config=DrunkConfig(
            rope_jitter_std=0.06,
        ),
    ),
    PresetRecipe(
        id="layer_skip",
        name="Speaking Without Thinking (Layer Skip)",
        category="architecture",
        badge="Residual Stream",
        summary="Middle decoder layers (20%-85%) have a 35% chance of being bypassed via identity residual.",
        lesson="Highlights Residual Stream redundancy: because each layer performs incremental refinement (x + f(x)), skipping a third of middle layers still yields recognizable language.",
        recommended_prompt="What would happen if the Earth suddenly stopped spinning for one second?",
        config=DrunkConfig(
            layer_skip_prob=0.14,
            skip_layer_start=0.25,
            skip_layer_end=0.85,
        ),
    ),
    PresetRecipe(
        id="prefill_vs_decode",
        name="Sober Read, Drunk Write (Decode Only)",
        category="inference",
        badge="Prefill vs Decode",
        summary="Prefill stays 100% sober; perturbations activate only during autoregressive Decode.",
        lesson="Contrasts the two phases of LLM serving: Prefill processes the entire prompt in parallel, while Decode generates token-by-token. Toggle to Prefill Only to compare!",
        recommended_prompt="List 5 practical tips for writing readable code, numbered 1 to 5.",
        config=DrunkConfig(
            phase_mode="decode_only",
            attn_keep_ratio=0.65,
            kv_noise_std=0.08,
            temperature=0.95,
        ),
    ),
    PresetRecipe(
        id="kv_evict_no_sink",
        name="KV Cache Amnesia (No-Sink Window)",
        category="inference",
        badge="KV Cache / StreamingLLM",
        summary="Caps KV Cache at 24 tokens with pure FIFO eviction (no Sink protection).",
        lesson="Demonstrates the KV Cache eviction problem: naive FIFO evicts initial sink tokens and degrades generation. Toggle 'Protect KV Sink' to see StreamingLLM fix it live!",
        recommended_prompt="Write a short 120-word story about an astronaut growing potatoes on Mars.",
        config=DrunkConfig(
            kv_max_len=24,
            kv_protect_sink=False,
            kv_sink_tokens=0,
        ),
    ),
    PresetRecipe(
        id="drunk_looping",
        name="Broken Record (Inverse Repeat Penalty)",
        category="inference",
        badge="Sampling Pipeline",
        summary="Sets Repetition Penalty to 0.82 (rewarding repeats) alongside high Temperature.",
        lesson="Shows how Sampling Pipeline stages interact: repetition penalty < 1.0 creates a positive feedback loop that causes classic drunken rambling.",
        recommended_prompt="What kind of drink would you recommend for a quiet Friday night?",
        config=DrunkConfig(
            temperature=1.1,
            top_p=0.95,
            repetition_penalty=0.88,
            logits_noise_std=0.3,
        ),
    ),
    PresetRecipe(
        id="long_island_cocktail",
        name="Long Island Iced Tea (House Cocktail)",
        category="cocktail",
        badge="Cocktail",
        summary="Mild embedding noise + 1/2 mid-deep sparse attention + 18% layer skip + gradual KV blur + tipsy sampling.",
        lesson="Combines moderate perturbations across architecture and runtime layers for coherent yet noticeably tipsy, wandering generation.",
        recommended_prompt="It is 2 AM and I cannot sleep. What do you think is the meaning of life?",
        config=DrunkConfig(
            embedding_noise_std=0.05,
            attn_keep_ratio=0.72,
            attn_protect_sink=True,
            attn_protect_recent=6,
            attn_temperature=1.15,
            attn_layer_start=0.4,
            attn_layer_end=1.0,
            layer_skip_prob=0.08,
            kv_noise_std=0.05,
            temperature=0.95,
            top_p=0.93,
            repetition_penalty=0.98,
        ),
    ),
]


def get_preset(preset_id: str) -> PresetRecipe:
    for p in PRESETS:
        if p.id == preset_id:
            return p
    raise KeyError(f"Unknown preset: {preset_id}")
