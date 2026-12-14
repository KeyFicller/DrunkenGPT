export const DEFAULT_CONFIG = {
  phase_mode: "both",
  embedding_noise_std: 0.0,
  rope_jitter_std: 0.0,
  attn_keep_ratio: 1.0,
  attn_protect_sink: true,
  attn_sink_tokens: 2,
  attn_protect_recent: 4,
  attn_per_head_mask: true,
  attn_temperature: 1.0,
  attn_head_dropout: 0.0,
  attn_layer_start: 0.0,
  attn_layer_end: 1.0,
  layer_skip_prob: 0.0,
  skip_layer_start: 0.25,
  skip_layer_end: 0.85,
  ffn_dropout: 0.0,
  ffn_noise_std: 0.0,
  kv_max_len: 0,
  kv_protect_sink: true,
  kv_sink_tokens: 4,
  kv_noise_std: 0.0,
  temperature: 0.7,
  top_k: 50,
  top_p: 0.9,
  repetition_penalty: 1.05,
  logits_noise_std: 0.0,
};

export const MAX_DRINKS = 5;

// Columns are drinks 1–5. Zero always uses the untouched baseline.
// Fixed settings apply only when a preset is active.
const profiles = {
  embedding: { embedding_noise_std: [0.12, 0.24, 0.38, 0.55, 0.78] },
  rope: { rope_jitter_std: [0.02, 0.04, 0.06, 0.08, 0.11] },
  attn_sparse_mid: {
    attn_keep_ratio: [0.78, 0.68, 0.60, 0.38, 0.27],
    attn_layer_start: 0.4, attn_protect_recent: 6,
  },
  attn_no_sink: {
    attn_keep_ratio: [0.94, 0.87, 0.78, 0.67, 0.52],
    attn_protect_sink: false, attn_sink_tokens: 0,
    attn_protect_recent: 2, attn_per_head_mask: false,
  },
  attn_blur: {
    attn_temperature: [1.20, 1.48, 1.87, 2.40, 3.10],
    attn_layer_start: [0.30, 0.25, 0.20, 0.15, 0.10],
  },
  layer_skip: { layer_skip_prob: [0.06, 0.13, 0.21, 0.30, 0.42] },
  ffn: {
    ffn_dropout: [0.02, 0.05, 0.09, 0.14, 0.21],
    ffn_noise_std: [0.01, 0.02, 0.04, 0.06, 0.09],
  },
  kv_cache: {
    kv_max_len: [72, 52, 40, 32, 16],
    kv_protect_sink: [true, true, true, true, false],
    kv_sink_tokens: [4, 4, 4, 3, 0],
    kv_noise_std: [0.02, 0.05, 0.09, 0.14, 0.20],
  },
  phase: {
    phase_mode: "decode_only",
    attn_keep_ratio: [0.92, 0.83, 0.73, 0.62, 0.49],
    kv_noise_std: [0.02, 0.04, 0.06, 0.09, 0.12],
    temperature: [0.74, 0.79, 0.86, 0.96, 1.08],
  },
  sampling: {
    temperature: [0.78, 0.89, 1.02, 1.17, 1.36],
    top_p: [0.91, 0.92, 0.94, 0.95, 0.97],
    repetition_penalty: [1.03, 1.00, 0.96, 0.90, 0.82],
    logits_noise_std: [0.06, 0.13, 0.23, 0.36, 0.52],
  },
  cocktail: {
    embedding_noise_std: [0.02, 0.04, 0.07, 0.11, 0.16],
    attn_keep_ratio: [0.93, 0.85, 0.76, 0.66, 0.54],
    attn_protect_recent: 6, attn_layer_start: 0.4,
    attn_temperature: [1.03, 1.06, 1.11, 1.17, 1.25],
    layer_skip_prob: [0.01, 0.03, 0.05, 0.08, 0.12],
    kv_noise_std: [0.01, 0.02, 0.04, 0.06, 0.09],
    temperature: [0.74, 0.79, 0.86, 0.95, 1.08],
    top_p: [0.91, 0.92, 0.93, 0.94, 0.95],
    repetition_penalty: [1.04, 1.03, 1.01, 0.98, 0.94],
  },
};

export function drinkConfig(id, level) {
  if (!Object.hasOwn(profiles, id) || !Number.isInteger(level) || level < 0 || level > MAX_DRINKS) {
    throw new RangeError(`Invalid drink preset: ${id} / ${level}`);
  }
  const cfg = { ...DEFAULT_CONFIG };
  if (level === 0) return cfg;
  for (const [key, value] of Object.entries(profiles[id])) {
    cfg[key] = Array.isArray(value) ? value[level - 1] : value;
  }
  return cfg;
}
