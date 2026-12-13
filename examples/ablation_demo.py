"""Minimal Python library demo: Sober vs single-variable Drunk ablations & intensity scaling."""

from drunken_gpt import DrunkConfig, DrunkenEngine, discover_local_models, get_preset


def main() -> None:
    models = discover_local_models()
    print("Discovered local CausalLM models:")
    for m in models:
        print(f"  - {m.model_id} ({m.architecture}, {m.num_layers}L, {m.num_heads}Q/{m.num_kv_heads}KV)")

    target = models[0].model_id if models else "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"\nLoading {target}...")
    engine = DrunkenEngine(target)
    print("Loaded:", engine.metadata())

    prompt = "Explain in three sentences why the sky is blue, and mention a different fruit in every sentence."

    print("\n" + "=" * 60)
    print("[SOBER BASELINE]")
    print(engine.generate(prompt, DrunkConfig(seed=42), max_new_tokens=96))

    for pid in ("attn_sparse_mid", "attn_no_sink", "rope_jitter", "layer_skip", "kv_evict_no_sink"):
        preset = get_preset(pid)
        print("\n" + "=" * 60)
        print(f"[{preset.name}] ({preset.badge})")
        out = engine.generate(prompt, preset.config, max_new_tokens=96)
        print(out)

    # Demonstrate intensity scaling ("Another Drink" = 1.6x)
    cocktail = get_preset("long_island_cocktail")
    print("\n" + "=" * 60)
    print(f"[{cocktail.name} x1.6 Intensity]")
    print(engine.generate(prompt, cocktail.config.scaled(1.6), max_new_tokens=96))


if __name__ == "__main__":
    main()
