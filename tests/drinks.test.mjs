import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULT_CONFIG, drinkConfig, MAX_DRINKS } from "../docs/engine/drinks.js";
import { BrowserDrunkenEngine } from "../docs/engine/transformer.js";

const strengths = {
  embedding: "embedding_noise_std",
  rope: "rope_jitter_std",
  attn_sparse_mid: "attn_keep_ratio",
  attn_no_sink: "attn_keep_ratio",
  attn_blur: "attn_temperature",
  layer_skip: "layer_skip_prob",
  ffn: "ffn_dropout",
  kv_cache: "kv_max_len",
  phase: "kv_noise_std",
  sampling: "temperature",
  cocktail: "layer_skip_prob",
};

test("all presets start sober and have five progressively stronger settings", () => {
  for (const [id, key] of Object.entries(strengths)) {
    const baseline = drinkConfig(id, 0);
    assert.deepEqual(baseline, DEFAULT_CONFIG);
    let previous = key === "kv_max_len" ? Infinity : baseline[key];
    for (let level = 1; level <= MAX_DRINKS; level++) {
      const cfg = drinkConfig(id, level);
      assert.deepEqual(Object.keys(cfg), Object.keys(baseline));
      for (const [name, value] of Object.entries(cfg)) {
        assert.equal(typeof value, typeof baseline[name], id + " " + name);
        if (typeof value === "number") assert.ok(Number.isFinite(value));
      }
      const decreases = key === "attn_keep_ratio" || key === "kv_max_len";
      assert.ok(decreases ? cfg[key] < previous : cfg[key] > previous, id);
      previous = cfg[key];
      cfg[key] = -1;
      assert.equal(drinkConfig(id, level)[key], previous);
    }
  }
});

test("changing mask draw counts cannot change sampling for identical logits", async () => {
  async function generate(draws) {
    const engine = Object.create(BrowserDrunkenEngine.prototype);
    engine.config = { num_hidden_layers: 1 };
    engine.tokenizer = {
      formatChatML: x => x, encode: () => [1], decode: ids => ids.join(""),
      addedTokens: new Map(),
    };
    const forward = rng => {
      for (let i = 0; i < draws; i++) rng();
      return new Float32Array(8);
    };
    engine._forwardPrefill = (ids, cache, cfg, rng) => forward(rng);
    engine._forwardOneToken = (id, pos, phase, cache, cfg, rng) => forward(rng);
    for await (const event of engine.streamGenerate("test", { ...DEFAULT_CONFIG, seed: 42 }, 16)) {
      if (event.type === "done") return event.text;
    }
  }
  const sober = await generate(0);
  assert.equal(sober.length, 16);
  assert.equal(await generate(123), sober);
});
