# DrunkenGPT

An educational white-box LLM architecture & inference lab: inject controlled "drunken" perturbations into real open-source Transformers (`Qwen2.5`, `Qwen3`, `Llama`, `Mistral`, `GPT-2`, etc.) to intuitively understand how every layer and runtime component works.

## Architecture & Injection Map

```mermaid
flowchart TD
    IN["Prompt Tokens"] --> EMB["1. Token Embedding | Injection: Relative Noise"]
    EMB --> LOOP_START["Decoder Layer l = 0 ... N-1"]

    subgraph LAYER["Transformer Decoder Block (Repeated N Layers)"]
        direction TB
        LOOP_START --> LN1["RMSNorm / LayerNorm"]
        LN1 --> QKV["Q / K / V Projections"]
        QKV --> ROPE["2. RoPE | Injection: Phase Angle Jitter"]
        ROPE --> KV["3. KV Cache (DrunkenCache) | Injection: Eviction & History Blur"]
        KV --> ATTN["4. Self-Attention (drunken_attn) | Injection: 1/x Sparse · Sink · Temp · Head Dropout"]
        ATTN --> RES1["Residual Add: x + Attn(x)"]
        RES1 --> LN2["RMSNorm / LayerNorm"]
        LN2 --> FFN["5. FFN / MLP | Injection: Neuron Dropout & Noise"]
        FFN --> RES2["6. Residual Bypass | Injection: Stochastic Layer Skip"]
    end

    RES2 --> FINAL_LN["Final Norm + LM Head -> Logits"]
    FINAL_LN --> SAMP["7. Sampling | Injection: Logits Noise · Repeat Penalty · Temp · Top-K/P"]
    SAMP --> OUT["Next Token"]
    OUT -->|"Autoregressive Decode Loop (Prefill Only / Decode Only / Both)"| EMB
```

## GitHub Pages (Zero-Backend Browser WebGPU Edition)

The `docs/` directory is a 100% static, zero-backend build powered by a custom WebGPU + JS white-box Transformer engine (`docs/engine/`) that downloads `HuggingFaceTB/SmolLM2-135M-Instruct` (BF16, ~269 MB) directly into the visitor's browser Cache API and runs all 8 white-box perturbation points client-side:

1. Push this repository to GitHub.
2. Go to **Settings -> Pages -> Build and deployment -> Source: Deploy from a branch**.
3. Select branch `main` and folder `/docs`, then click **Save**.

To preview the static GitHub Pages build locally:
```bash
python3 -m http.server 8766 --directory docs
# Open http://127.0.0.1:8766
```

## Quick Start (Local Python + PyTorch)

```bash
# Install dependencies (Python 3.12+)
uv sync --python 3.12

# Launch the interactive Web Lab (auto-discovers locally cached HF CausalLMs)
uv run drunken-lab
# Open http://127.0.0.1:8765

# Or run the Python library ablation demo
uv run python examples/ablation_demo.py
```

## Python Library Usage

```python
from drunken_gpt import DrunkConfig, DrunkenEngine, get_preset

engine = DrunkenEngine("Qwen/Qwen2.5-0.5B-Instruct")
prompt = "Explain why the sky is blue in three sentences, mentioning a fruit in each."

# Sober baseline
print(engine.generate(prompt, DrunkConfig(seed=42)))

# Single-point injection: 1/x mid-deep sparse attention
preset = get_preset("attn_sparse_mid")
print(engine.generate(prompt, preset.config))

# Pour another drink (scale perturbation intensity to 1.4x)
print(engine.generate(prompt, preset.config.scaled(1.4)))
```
