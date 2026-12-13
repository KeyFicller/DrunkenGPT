"""Transparent token sampling pipeline with step-level telemetry for teaching."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F

from .config import DrunkConfig


@dataclass
class TokenCandidate:
    token_id: int
    text: str
    prob: float
    raw_prob: float


@dataclass
class SampleTelemetry:
    selected_id: int
    selected_text: str
    selected_prob: float
    entropy: float
    top_candidates: list[TokenCandidate] = field(default_factory=list)


def sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    config: DrunkConfig,
    tokenizer,
    generator: torch.Generator | None = None,
) -> tuple[int, SampleTelemetry]:
    """Run an explicit, readable LLM sampling pipeline:

    1. Raw softmax baseline (for educational comparison)
    2. Optional Logits Gaussian noise (stochastic perturbation)
    3. Repetition Penalty (>1 penalizes repeats; <1 encourages drunken looping!)
    4. Temperature scaling
    5. Top-K filtering
    6. Top-P (nucleus) filtering
    7. Multinomial sampling
    """
    # logits shape: [vocab_size]
    logits = logits.float().clone()

    # 1. Raw probabilities before any sampling distortion
    raw_probs = F.softmax(logits, dim=-1)

    # 2. Direct Logits Gaussian noise
    if config.logits_noise_std > 0.0:
        noise = torch.randn(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
        logits = logits + noise * config.logits_noise_std

    # 3. Repetition penalty (classic Keskar et al. formula, extended to support < 1.0)
    if abs(config.repetition_penalty - 1.0) > 1e-4 and generated_ids:
        unique_ids = torch.tensor(list(set(generated_ids)), device=logits.device, dtype=torch.long)
        score = logits[unique_ids]
        penalty = config.repetition_penalty
        # When penalty > 1: shrink positive logits, amplify negative logits (discourage repeats).
        # When penalty < 1: amplify positive logits, shrink negative logits (encourage looping!).
        score = torch.where(score > 0, score / penalty, score * penalty)
        logits[unique_ids] = score

    # 4. Temperature scaling
    temp = max(config.temperature, 1e-4)
    logits = logits / temp

    # 5. Top-K filtering
    if config.top_k > 0 and config.top_k < logits.shape[-1]:
        top_k_vals, _ = torch.topk(logits, config.top_k)
        kth_val = top_k_vals[-1]
        logits = torch.where(logits < kth_val, torch.full_like(logits, float("-inf")), logits)

    # 6. Top-P (Nucleus) filtering
    if 0.0 < config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative probability above threshold (keep at least 1 token)
        sorted_indices_to_remove = cumulative_probs > config.top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = float("-inf")

    # 7. Final probability distribution & entropy
    probs = F.softmax(logits, dim=-1)
    # Guard against NaN/Inf from extreme perturbations
    if torch.isnan(probs).any() or torch.isinf(probs).any() or probs.sum() <= 0:
        probs = raw_probs

    safe_probs = probs.clamp(min=1e-12)
    entropy = float(-(probs * safe_probs.log()).sum().item())
    if math.isnan(entropy) or math.isinf(entropy):
        entropy = 0.0

    # Sample next token
    next_token = int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    # Collect Top-5 candidates for live UI bar chart
    top_probs, top_ids = torch.topk(probs, k=min(5, probs.shape[-1]))
    candidates: list[TokenCandidate] = []
    for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
        candidates.append(
            TokenCandidate(
                token_id=tid,
                text=tokenizer.decode([tid], skip_special_tokens=False),
                prob=round(float(p), 4),
                raw_prob=round(float(raw_probs[tid].item()), 4),
            )
        )

    selected_text = tokenizer.decode([next_token], skip_special_tokens=False)
    telemetry = SampleTelemetry(
        selected_id=next_token,
        selected_text=selected_text,
        selected_prob=round(float(probs[next_token].item()), 4),
        entropy=round(entropy, 3),
        top_candidates=candidates,
    )
    return next_token, telemetry
