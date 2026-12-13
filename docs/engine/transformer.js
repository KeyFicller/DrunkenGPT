/**
 * Pure-browser White-Box Llama/SmolLM2 Transformer Engine with all 8 Drunken injection points.
 * Linear projections run on WebGPU (or CPU fallback); Embedding, RoPE, Self-Attention,
 * Residual Skip, FFN, KV Cache, and Sampling run transparently in Float32Array.
 */

import { bf16SliceToF32, fetchJsonWithCache, fetchWithCache, getPackedBf16U32, parseSafetensors } from "./safetensors.js?v=5";
import { BPETokenizer } from "./tokenizer.js?v=5";
import { MatVecBackend } from "./webgpu_matvec.js?v=5";

export const BROWSER_MODELS = [
  {
    id: "Qwen/Qwen2.5-0.5B-Instruct",
    label: "Qwen/Qwen2.5-0.5B-Instruct (ZH+EN · 942 MB)",
    sizeMb: 942,
  },
  {
    id: "HuggingFaceTB/SmolLM2-135M-Instruct",
    label: "HuggingFaceTB/SmolLM2-135M-Instruct (EN Fast · 269 MB)",
    sizeMb: 269,
  },
  {
    id: "HuggingFaceTB/SmolLM2-360M-Instruct",
    label: "HuggingFaceTB/SmolLM2-360M-Instruct (EN · 724 MB)",
    sizeMb: 724,
  },
];

/** Mulberry32 deterministic PRNG for reproducible Sober vs Drunk runs. */
function makeRng(seed) {
  let a = (seed ?? 42) >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function vecStd(arr) {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  const mean = sum / arr.length;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return Math.max(Math.sqrt(sq / arr.length), 1e-4);
}

function rmsNorm(x, weight, eps) {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const inv = 1.0 / Math.sqrt(ss / n + eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
  return out;
}

export class BrowserDrunkenEngine {
  constructor() {
    this.loaded = false;
    this.modelId = null;
    this.config = null;
    this.tokenizer = null;
    this.backend = new MatVecBackend();
    this.embedMeta = null;
    this.normWeights = [];
    this.attnBiases = [];
    this.finalNormWeight = null;
    this.invFreq = null;
  }

  metadata() {
    if (!this.config) return null;
    return {
      model_id: this.modelId,
      architecture: (this.config.architectures && this.config.architectures[0]) || this.config.model_type,
      device: this.backend.mode === "webgpu" ? "WebGPU" : "CPU",
      dtype: "bf16",
      num_layers: this.config.num_hidden_layers,
      num_heads: this.config.num_attention_heads,
      num_kv_heads: this.config.num_key_value_heads,
      hidden_size: this.config.hidden_size,
    };
  }

  async load(modelId, onStatus) {
    const targetId = modelId || BROWSER_MODELS[0].id;
    if (this.loaded && this.modelId === targetId) return this.metadata();

    this.loaded = false;
    this.backend.clearWeights();

    const modelBase = `https://huggingface.co/${targetId}/resolve/main`;
    onStatus?.({ stage: "init", message: "Initializing WebGPU..." });
    const mode = await this.backend.init();

    onStatus?.({ stage: "config", message: `Fetching config & tokenizer for ${targetId}...` });
    const [cfg, tokJson] = await Promise.all([
      fetchJsonWithCache(`${modelBase}/config.json`),
      fetchJsonWithCache(`${modelBase}/tokenizer.json`),
    ]);
    this.config = cfg;
    this.tokenizer = new BPETokenizer(tokJson);

    onStatus?.({ stage: "weights", message: `Downloading ${targetId} weights (cached after 1st load)...`, progress: 0 });
    const weightsBuf = await fetchWithCache(`${modelBase}/model.safetensors`, (loaded, total, fromCache) => {
      onStatus?.({
        stage: "weights",
        modelId: targetId,
        loaded,
        total,
        fromCache,
        progress: total ? loaded / total : 1,
      });
    });

    onStatus?.({ stage: "upload", message: `Uploading tensors to ${mode.toUpperCase()}...`, progress: 1 });
    const tensors = parseSafetensors(weightsBuf);

    // Tied embedding & LM head (fallback to separate lm_head.weight if not tied)
    this.embedMeta = tensors.get("model.embed_tokens.weight");
    const lmHeadMeta = tensors.get("lm_head.weight") || this.embedMeta;
    this.backend.registerWeight(
      "lm_head",
      lmHeadMeta.shape[0],
      lmHeadMeta.shape[1],
      getPackedBf16U32(lmHeadMeta)
    );

    const fnMeta = tensors.get("model.norm.weight");
    this.finalNormWeight = bf16SliceToF32(fnMeta.buffer, fnMeta.byteStart, cfg.hidden_size);

    this.normWeights = [];
    this.attnBiases = [];
    for (let l = 0; l < cfg.num_hidden_layers; l++) {
      const p = `model.layers.${l}`;
      const ln1 = tensors.get(`${p}.input_layernorm.weight`);
      const ln2 = tensors.get(`${p}.post_attention_layernorm.weight`);
      this.normWeights.push({
        ln1: bf16SliceToF32(ln1.buffer, ln1.byteStart, cfg.hidden_size),
        ln2: bf16SliceToF32(ln2.buffer, ln2.byteStart, cfg.hidden_size),
      });

      const qb = tensors.get(`${p}.self_attn.q_proj.bias`);
      const kb = tensors.get(`${p}.self_attn.k_proj.bias`);
      const vb = tensors.get(`${p}.self_attn.v_proj.bias`);
      this.attnBiases.push({
        q: qb ? bf16SliceToF32(qb.buffer, qb.byteStart, qb.shape[0]) : null,
        k: kb ? bf16SliceToF32(kb.buffer, kb.byteStart, kb.shape[0]) : null,
        v: vb ? bf16SliceToF32(vb.buffer, vb.byteStart, vb.shape[0]) : null,
      });

      const names = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
      ];
      for (const n of names) {
        const full = `${p}.${n}.weight`;
        const meta = tensors.get(full);
        this.backend.registerWeight(`${p}.${n}`, meta.shape[0], meta.shape[1], getPackedBf16U32(meta));
      }
      this.backend.registerFusedMlp(p);
    }

    // Precompute RoPE inverse frequencies
    const headDim = cfg.hidden_size / cfg.num_attention_heads;
    const half = headDim / 2;
    this.invFreq = new Float32Array(half);
    const theta = cfg.rope_theta || 100000;
    for (let i = 0; i < half; i++) {
      this.invFreq[i] = 1.0 / Math.pow(theta, (2 * i) / headDim);
    }

    this.modelId = targetId;
    this.loaded = true;
    onStatus?.({ stage: "ready", message: "Ready" });
    return this.metadata();
  }

  _lookupEmbedding(tokenId) {
    const dim = this.config.hidden_size;
    const byteStart = this.embedMeta.byteStart + tokenId * dim * 2;
    return bf16SliceToF32(this.embedMeta.buffer, byteStart, dim);
  }

  _applyRope(vec, numHeads, headDim, pos, jitterStd, rng) {
    const half = headDim / 2;
    const cos = new Float32Array(half);
    const sin = new Float32Array(half);
    for (let i = 0; i < half; i++) {
      let angle = pos * this.invFreq[i];
      if (jitterStd > 0) angle += randn(rng) * jitterStd;
      cos[i] = Math.cos(angle);
      sin[i] = Math.sin(angle);
    }
    for (let h = 0; h < numHeads; h++) {
      const base = h * headDim;
      for (let i = 0; i < half; i++) {
        const x0 = vec[base + i];
        const x1 = vec[base + i + half];
        vec[base + i] = x0 * cos[i] - x1 * sin[i];
        vec[base + i + half] = x1 * cos[i] + x0 * sin[i];
      }
    }
  }

  /** Batched Prefill pass: processes all T prompt tokens per layer (4x-8x faster on CPU!). */
  async _forwardPrefill(promptIds, kvCache, cfg, rng, probe, signal) {
    const C = this.config;
    const H = C.hidden_size;
    const nHeads = C.num_attention_heads;
    const nKvHeads = C.num_key_value_heads;
    const headDim = H / nHeads;
    const kvGroups = nHeads / nKvHeads;
    const eps = C.rms_norm_eps || 1e-5;
    const nLayers = C.num_hidden_layers;
    const T = promptIds.length;

    const active = cfg.phase_mode === "both" || cfg.phase_mode === "prefill_only";
    const inRange = (l, s, e) => {
      const lo = Math.floor(s * nLayers);
      const hi = e >= 1.0 ? nLayers : Math.max(lo + 1, Math.floor(e * nLayers));
      return l >= lo && l < hi;
    };

    let xs = promptIds.map(id => {
      const v = this._lookupEmbedding(id);
      if (active && cfg.embedding_noise_std > 0) {
        const s = vecStd(v) * cfg.embedding_noise_std;
        for (let i = 0; i < H; i++) v[i] += randn(rng) * s;
      }
      return v;
    });

    for (let l = 0; l < nLayers; l++) {
      if (signal?.aborted) return null;
      const p = `model.layers.${l}`;
      const residuals = xs;
      const normedList = xs.map(x => rmsNorm(x, this.normWeights[l].ln1, eps));

      // Batched Q, K, V projections for all T tokens at once
      const [qList, kList, vList] = await this.backend.matmulBatchList(
        [`${p}.self_attn.q_proj`, `${p}.self_attn.k_proj`, `${p}.self_attn.v_proj`],
        normedList
      );
      const biases = this.attnBiases[l];
      const ropeJit = active ? cfg.rope_jitter_std : 0;
      const layerCache = kvCache[l];

      for (let t = 0; t < T; t++) {
        const q = qList[t], k = kList[t], v = vList[t];
        if (biases.q) for (let i = 0; i < q.length; i++) q[i] += biases.q[i];
        if (biases.k) for (let i = 0; i < k.length; i++) k[i] += biases.k[i];
        if (biases.v) for (let i = 0; i < v.length; i++) v[i] += biases.v[i];
        this._applyRope(q, nHeads, headDim, t, ropeJit, rng);
        this._applyRope(k, nKvHeads, headDim, t, ropeJit, rng);
        layerCache.k.push(k);
        layerCache.v.push(v);
      }

      // Apply KV eviction once after prefill if kv_max_len < T
      if (active && cfg.kv_max_len > 0 && layerCache.k.length > cfg.kv_max_len) {
        const overflow = layerCache.k.length - cfg.kv_max_len;
        if (cfg.kv_protect_sink && cfg.kv_sink_tokens > 0 && cfg.kv_sink_tokens < cfg.kv_max_len) {
          const sink = cfg.kv_sink_tokens;
          const recent = cfg.kv_max_len - sink;
          layerCache.k = [...layerCache.k.slice(0, sink), ...layerCache.k.slice(-recent)];
          layerCache.v = [...layerCache.v.slice(0, sink), ...layerCache.v.slice(-recent)];
        } else {
          layerCache.k = layerCache.k.slice(-cfg.kv_max_len);
          layerCache.v = layerCache.v.slice(-cfg.kv_max_len);
        }
        if (l === 0) probe.kvEvictedTotal += overflow;
      }
      if (l === 0) probe.kvSeqLen = layerCache.k.length;

      // Causal Self-Attention across T prompt positions
      const attnLayerActive = active && inRange(l, cfg.attn_layer_start, cfg.attn_layer_end);
      const invScale = (1.0 / Math.sqrt(headDim)) / (attnLayerActive ? Math.max(cfg.attn_temperature, 0.2) : 1.0);
      const attnOutList = new Array(T);

      for (let t = 0; t < T; t++) {
        const q = qList[t];
        const kvLen = Math.min(t + 1, layerCache.k.length);
        const attnOut = new Float32Array(H);

        for (let h = 0; h < nHeads; h++) {
          if (attnLayerActive && cfg.attn_head_dropout > 0 && rng() < cfg.attn_head_dropout) continue;
          const kvh = Math.floor(h / kvGroups);
          const qOff = h * headDim;
          const kvOff = kvh * headDim;
          const scores = new Float32Array(kvLen);
          let maxScore = -Infinity;
          let keptCount = 0;

          for (let j = 0; j < kvLen; j++) {
            let keep = true;
            if (attnLayerActive && cfg.attn_keep_ratio < 0.999 && kvLen > 1) {
              const isSink = cfg.attn_protect_sink && j < cfg.attn_sink_tokens;
              const isRecent = j >= kvLen - cfg.attn_protect_recent;
              keep = isSink || isRecent || j === kvLen - 1 || rng() < cfg.attn_keep_ratio;
            }
            if (!keep) { scores[j] = -Infinity; continue; }
            keptCount++;
            const kj = layerCache.k[j];
            let dot = 0;
            for (let d = 0; d < headDim; d++) dot += q[qOff + d] * kj[kvOff + d];
            const sc = dot * invScale;
            scores[j] = sc;
            if (sc > maxScore) maxScore = sc;
          }
          if (t === T - 1 && attnLayerActive && cfg.attn_keep_ratio < 0.999 && kvLen > 1) {
            probe.keptRatios.push(keptCount / kvLen);
          }

          let sumExp = 0;
          for (let j = 0; j < kvLen; j++) {
            if (scores[j] === -Infinity) scores[j] = 0;
            else { const e = Math.exp(scores[j] - maxScore); scores[j] = e; sumExp += e; }
          }
          const invSum = sumExp > 0 ? 1.0 / sumExp : 0;
          for (let j = 0; j < kvLen; j++) {
            const w = scores[j] * invSum;
            if (w === 0) continue;
            const vj = layerCache.v[j];
            for (let d = 0; d < headDim; d++) attnOut[qOff + d] += w * vj[kvOff + d];
          }
        }
        attnOutList[t] = attnOut;
      }

      if (active && cfg.layer_skip_prob > 0 && inRange(l, cfg.skip_layer_start, cfg.skip_layer_end)) {
        if (rng() < cfg.layer_skip_prob) {
          probe.skippedCount++;
          xs = residuals;
          continue;
        }
      }

      // Batched o_proj
      const oList = await this.backend.matmulList(`${p}.self_attn.o_proj`, attnOutList);
      const postAttnList = new Array(T);
      const normed2List = new Array(T);
      for (let t = 0; t < T; t++) {
        const pa = new Float32Array(H);
        const r = residuals[t], o = oList[t];
        for (let i = 0; i < H; i++) pa[i] = r[i] + o[i];
        postAttnList[t] = pa;
        normed2List[t] = rmsNorm(pa, this.normWeights[l].ln2, eps);
      }

      // Batched SwiGLU MLP
      const [gateList, upList] = await this.backend.matmulBatchList(
        [`${p}.mlp.gate_proj`, `${p}.mlp.up_proj`],
        normed2List
      );
      const interList = new Array(T);
      for (let t = 0; t < T; t++) {
        const gArr = gateList[t], uArr = upList[t];
        const inter = new Float32Array(gArr.length);
        for (let i = 0; i < gArr.length; i++) {
          const g = gArr[i];
          inter[i] = (g / (1.0 + Math.exp(-g))) * uArr[i];
        }
        interList[t] = inter;
      }
      const ffnList = await this.backend.matmulList(`${p}.mlp.down_proj`, interList);

      xs = new Array(T);
      for (let t = 0; t < T; t++) {
        const ffnOut = ffnList[t];
        if (active && cfg.ffn_dropout > 0) {
          const scale = 1.0 / Math.max(1 - cfg.ffn_dropout, 0.1);
          for (let i = 0; i < H; i++) ffnOut[i] = rng() >= cfg.ffn_dropout ? ffnOut[i] * scale : 0;
        }
        if (active && cfg.ffn_noise_std > 0) {
          const s = vecStd(ffnOut) * cfg.ffn_noise_std;
          for (let i = 0; i < H; i++) ffnOut[i] += randn(rng) * s;
        }
        const out = new Float32Array(H);
        const pa = postAttnList[t];
        for (let i = 0; i < H; i++) out[i] = pa[i] + ffnOut[i];
        xs[t] = out;
      }
    }

    const finalNormed = rmsNorm(xs[T - 1], this.finalNormWeight, eps);
    return await this.backend.matvec("lm_head", finalNormed);
  }

  async _forwardOneToken(tokenId, pos, phase, kvCache, cfg, rng, probe, computeLogits = true) {
    const C = this.config;
    const H = C.hidden_size;
    const nHeads = C.num_attention_heads;
    const nKvHeads = C.num_key_value_heads;
    const headDim = H / nHeads;
    const kvGroups = nHeads / nKvHeads;
    const eps = C.rms_norm_eps || 1e-5;
    const nLayers = C.num_hidden_layers;

    const active =
      cfg.phase_mode === "both" ||
      (cfg.phase_mode === "prefill_only" && phase === "prefill") ||
      (cfg.phase_mode === "decode_only" && phase === "decode");

    const inRange = (l, s, e) => {
      const lo = Math.floor(s * nLayers);
      const hi = e >= 1.0 ? nLayers : Math.max(lo + 1, Math.floor(e * nLayers));
      return l >= lo && l < hi;
    };

    // 1. Token Embedding + optional signal-relative noise
    let x = this._lookupEmbedding(tokenId);
    if (active && cfg.embedding_noise_std > 0) {
      const s = vecStd(x) * cfg.embedding_noise_std;
      for (let i = 0; i < H; i++) x[i] += randn(rng) * s;
    }

    // 2. Decoder Layers
    for (let l = 0; l < nLayers; l++) {
      const p = `model.layers.${l}`;
      const residualIn = x;
      const normed = rmsNorm(x, this.normWeights[l].ln1, eps);

      // Q, K, V projections in 1 GPU batch (+ optional Qwen2 biases)
      const [q, k, v] = await this.backend.matvecBatch(
        [`${p}.self_attn.q_proj`, `${p}.self_attn.k_proj`, `${p}.self_attn.v_proj`],
        normed
      );
      const biases = this.attnBiases[l];
      if (biases.q) for (let i = 0; i < q.length; i++) q[i] += biases.q[i];
      if (biases.k) for (let i = 0; i < k.length; i++) k[i] += biases.k[i];
      if (biases.v) for (let i = 0; i < v.length; i++) v[i] += biases.v[i];

      // RoPE (+ optional phase jitter)
      const ropeJit = active ? cfg.rope_jitter_std : 0;
      this._applyRope(q, nHeads, headDim, pos, ropeJit, rng);
      this._applyRope(k, nKvHeads, headDim, pos, ropeJit, rng);

      // KV Cache update (+ optional cumulative blur + FIFO/StreamingLLM eviction)
      const layerCache = kvCache[l];
      if (active && cfg.kv_noise_std > 0 && layerCache.k.length > 0) {
        const stepFactor = cfg.kv_noise_std * 0.15;
        for (let t = 0; t < layerCache.k.length; t++) {
          const ks = vecStd(layerCache.k[t]) * stepFactor;
          const vs = vecStd(layerCache.v[t]) * stepFactor;
          for (let i = 0; i < layerCache.k[t].length; i++) {
            layerCache.k[t][i] += randn(rng) * ks;
            layerCache.v[t][i] += randn(rng) * vs;
          }
        }
      }
      layerCache.k.push(k);
      layerCache.v.push(v);

      if (active && cfg.kv_max_len > 0 && layerCache.k.length > cfg.kv_max_len) {
        const overflow = layerCache.k.length - cfg.kv_max_len;
        if (cfg.kv_protect_sink && cfg.kv_sink_tokens > 0 && cfg.kv_sink_tokens < cfg.kv_max_len) {
          const sink = cfg.kv_sink_tokens;
          const recent = cfg.kv_max_len - sink;
          layerCache.k = [...layerCache.k.slice(0, sink), ...layerCache.k.slice(-recent)];
          layerCache.v = [...layerCache.v.slice(0, sink), ...layerCache.v.slice(-recent)];
        } else {
          layerCache.k = layerCache.k.slice(-cfg.kv_max_len);
          layerCache.v = layerCache.v.slice(-cfg.kv_max_len);
        }
        if (l === 0) probe.kvEvictedTotal += overflow;
      }
      if (l === 0) probe.kvSeqLen = layerCache.k.length;

      // Self-Attention (1/x sparse mask, Sink, Recent, Softmax Temp, Head Dropout)
      const kvLen = layerCache.k.length;
      const attnLayerActive = active && inRange(l, cfg.attn_layer_start, cfg.attn_layer_end);
      const invScale = (1.0 / Math.sqrt(headDim)) / (attnLayerActive ? Math.max(cfg.attn_temperature, 0.2) : 1.0);
      const attnOut = new Float32Array(H);

      // Precompute shared mask if per_head_mask is false
      let sharedKeep = null;
      if (attnLayerActive && cfg.attn_keep_ratio < 0.999 && kvLen > 1 && !cfg.attn_per_head_mask) {
        sharedKeep = new Uint8Array(kvLen);
        for (let t = 0; t < kvLen; t++) {
          const isSink = cfg.attn_protect_sink && t < cfg.attn_sink_tokens;
          const isRecent = t >= kvLen - cfg.attn_protect_recent;
          sharedKeep[t] = (isSink || isRecent || rng() < cfg.attn_keep_ratio) ? 1 : 0;
        }
        sharedKeep[kvLen - 1] = 1;
      }

      for (let h = 0; h < nHeads; h++) {
        // Head Dropout
        if (attnLayerActive && cfg.attn_head_dropout > 0 && rng() < cfg.attn_head_dropout) {
          continue;
        }
        const kvh = Math.floor(h / kvGroups);
        const qOff = h * headDim;
        const kvOff = kvh * headDim;

        const scores = new Float32Array(kvLen);
        let maxScore = -Infinity;
        let keptCount = 0;

        for (let t = 0; t < kvLen; t++) {
          let keep = true;
          if (attnLayerActive && cfg.attn_keep_ratio < 0.999 && kvLen > 1) {
            if (sharedKeep) {
              keep = sharedKeep[t] === 1;
            } else {
              const isSink = cfg.attn_protect_sink && t < cfg.attn_sink_tokens;
              const isRecent = t >= kvLen - cfg.attn_protect_recent;
              keep = isSink || isRecent || t === kvLen - 1 || rng() < cfg.attn_keep_ratio;
            }
          }
          if (!keep) {
            scores[t] = -Infinity;
            continue;
          }
          keptCount++;
          const kt = layerCache.k[t];
          let dot = 0;
          for (let d = 0; d < headDim; d++) dot += q[qOff + d] * kt[kvOff + d];
          const sc = dot * invScale;
          scores[t] = sc;
          if (sc > maxScore) maxScore = sc;
        }

        if (attnLayerActive && cfg.attn_keep_ratio < 0.999 && kvLen > 1) {
          probe.keptRatios.push(keptCount / kvLen);
        }

        // Softmax
        let sumExp = 0;
        for (let t = 0; t < kvLen; t++) {
          if (scores[t] === -Infinity) {
            scores[t] = 0;
          } else {
            const e = Math.exp(scores[t] - maxScore);
            scores[t] = e;
            sumExp += e;
          }
        }
        const invSum = sumExp > 0 ? 1.0 / sumExp : 0;
        const headScale = attnLayerActive && cfg.attn_head_dropout > 0 ? 1.0 / Math.max(1 - cfg.attn_head_dropout, 0.1) : 1.0;

        for (let t = 0; t < kvLen; t++) {
          const w = scores[t] * invSum * headScale;
          if (w === 0) continue;
          const vt = layerCache.v[t];
          for (let d = 0; d < headDim; d++) {
            attnOut[qOff + d] += w * vt[kvOff + d];
          }
        }
      }

      // Residual Skip check (after KV cache stays aligned!)
      if (active && cfg.layer_skip_prob > 0 && inRange(l, cfg.skip_layer_start, cfg.skip_layer_end)) {
        if (rng() < cfg.layer_skip_prob) {
          probe.skippedCount++;
          x = residualIn;
          continue;
        }
      }

      const oProj = await this.backend.matvec(`${p}.self_attn.o_proj`, attnOut);
      const postAttn = new Float32Array(H);
      for (let i = 0; i < H; i++) postAttn[i] = residualIn[i] + oProj[i];

      // SwiGLU FFN (use fused single-submit GPU MLP when FFN perturbation is off)
      const normed2 = rmsNorm(postAttn, this.normWeights[l].ln2, eps);
      const ffnOut = await this.backend.fusedSwiGluMlp(p, normed2);

      if (active && cfg.ffn_dropout > 0) {
        const scale = 1.0 / Math.max(1 - cfg.ffn_dropout, 0.1);
        for (let i = 0; i < H; i++) {
          ffnOut[i] = rng() >= cfg.ffn_dropout ? ffnOut[i] * scale : 0;
        }
      }
      if (active && cfg.ffn_noise_std > 0) {
        const s = vecStd(ffnOut) * cfg.ffn_noise_std;
        for (let i = 0; i < H; i++) ffnOut[i] += randn(rng) * s;
      }

      x = new Float32Array(H);
      for (let i = 0; i < H; i++) x[i] = postAttn[i] + ffnOut[i];
    }

    if (!computeLogits) return null;
    const finalNormed = rmsNorm(x, this.finalNormWeight, eps);
    return await this.backend.matvec("lm_head", finalNormed);
  }

  _sample(rawLogits, generatedIds, cfg, rng) {
    const V = rawLogits.length;
    const logits = new Float32Array(rawLogits);

    // Fast raw softmax partition (skip negligible logits < maxRaw - 18)
    let maxRaw = -Infinity;
    for (let i = 0; i < V; i++) if (rawLogits[i] > maxRaw) maxRaw = rawLogits[i];
    const expCut = maxRaw - 18.0;
    let sumRaw = 0;
    for (let i = 0; i < V; i++) {
      if (rawLogits[i] > expCut) sumRaw += Math.exp(rawLogits[i] - maxRaw);
    }

    // Logits noise
    if (cfg.logits_noise_std > 0) {
      for (let i = 0; i < V; i++) logits[i] += randn(rng) * cfg.logits_noise_std;
    }

    // Repetition penalty (<1 encourages looping)
    if (Math.abs(cfg.repetition_penalty - 1.0) > 1e-4 && generatedIds.length > 0) {
      const seen = new Set(generatedIds);
      const pen = cfg.repetition_penalty;
      for (const id of seen) {
        logits[id] = logits[id] > 0 ? logits[id] / pen : logits[id] * pen;
      }
    }

    // Temperature
    const temp = Math.max(cfg.temperature, 0.05);
    for (let i = 0; i < V; i++) logits[i] /= temp;

    // Sort top candidates for Top-K / Top-P (keep top 128 for speed)
    const keepK = cfg.top_k > 0 ? Math.min(cfg.top_k, 128) : 128;
    const topIdx = new Int32Array(keepK);
    const topVal = new Float32Array(keepK).fill(-Infinity);
    let minPos = 0;
    for (let i = 0; i < V; i++) {
      const v = logits[i];
      if (v > topVal[minPos]) {
        topVal[minPos] = v;
        topIdx[minPos] = i;
        minPos = 0;
        for (let j = 1; j < keepK; j++) {
          if (topVal[j] < topVal[minPos]) minPos = j;
        }
      }
    }

    const pairs = [];
    for (let i = 0; i < keepK; i++) {
      if (topVal[i] > -Infinity) pairs.push([topIdx[i], topVal[i]]);
    }
    pairs.sort((a, b) => b[1] - a[1]);

    const maxV = pairs[0][1];
    let sumE = 0;
    const probs = pairs.map(([, v]) => {
      const e = Math.exp(v - maxV);
      sumE += e;
      return e;
    });
    for (let i = 0; i < probs.length; i++) probs[i] /= sumE;

    // Top-P cutoff
    let cut = probs.length;
    if (cfg.top_p < 1.0) {
      let cum = 0;
      for (let i = 0; i < probs.length; i++) {
        cum += probs[i];
        if (cum > cfg.top_p) {
          cut = Math.max(1, i + 1);
          break;
        }
      }
    }

    let renorm = 0;
    for (let i = 0; i < cut; i++) renorm += probs[i];
    for (let i = 0; i < cut; i++) probs[i] /= renorm;

    // Entropy
    let entropy = 0;
    for (let i = 0; i < cut; i++) {
      const p = Math.max(probs[i], 1e-12);
      entropy -= p * Math.log(p);
    }

    // Multinomial draw
    const r = rng();
    let acc = 0;
    let chosenIdx = pairs[0][0];
    for (let i = 0; i < cut; i++) {
      acc += probs[i];
      if (r <= acc) {
        chosenIdx = pairs[i][0];
        break;
      }
    }

    const topCandidates = [];
    for (let i = 0; i < Math.min(5, cut); i++) {
      const tid = pairs[i][0];
      const rawP = rawLogits[tid] > expCut ? Math.exp(rawLogits[tid] - maxRaw) / sumRaw : 0;
      topCandidates.push({
        token_id: tid,
        text: this.tokenizer.decode([tid], false),
        prob: Number(probs[i].toFixed(4)),
        raw_prob: Number(rawP.toFixed(4)),
      });
    }

    return {
      tokenId: chosenIdx,
      sampling: {
        selected_prob: Number(probs[0].toFixed(4)),
        entropy: Number(entropy.toFixed(3)),
        top_candidates: topCandidates,
      },
    };
  }

  async *streamGenerate(prompt, cfg, maxNewTokens = 100, signal = null) {
    const formatted = this.tokenizer.formatChatML(prompt);
    const promptIds = this.tokenizer.encode(formatted);
    const nLayers = this.config.num_hidden_layers;
    const kvCache = Array.from({ length: nLayers }, () => ({ k: [], v: [] }));
    const rng = makeRng(cfg.seed ?? 42);
    const eosSet = new Set();
    const addEos = (v) => {
      if (Array.isArray(v)) v.forEach(x => eosSet.add(x));
      else if (typeof v === "number") eosSet.add(v);
    };
    addEos(this.config.eos_token_id);
    if (this.tokenizer.addedTokens.has("<|im_end|>")) eosSet.add(this.tokenizer.addedTokens.get("<|im_end|>"));
    if (this.tokenizer.addedTokens.has("<|endoftext|>")) eosSet.add(this.tokenizer.addedTokens.get("<|endoftext|>"));

    const probe = { skippedCount: 0, keptRatios: [], kvSeqLen: 0, kvEvictedTotal: 0 };

    // PHASE 1: BATCHED PREFILL (4x-8x faster on CPU, computes lm_head once!)
    const t0 = performance.now();
    let logits = await this._forwardPrefill(promptIds, kvCache, cfg, rng, probe, signal);
    if (!logits || signal?.aborted) return;
    const prefillMs = Number((performance.now() - t0).toFixed(1));

    const generatedIds = [];
    let prevDecoded = "";
    let step = 0;

    // Emit first token from Prefill
    let { tokenId, sampling } = this._sample(logits, generatedIds, cfg, rng);
    if (eosSet.has(tokenId)) {
      yield { type: "done", text: "", total_tokens: 0, prefill_ms: prefillMs };
      return;
    }
    generatedIds.push(tokenId);
    let full = this.tokenizer.decode(generatedIds, true).replace(/\uFFFD+$/g, "");
    let delta = full.slice(prevDecoded.length);
    prevDecoded = full;

    yield {
      type: "token",
      step: 0,
      phase: "prefill",
      delta,
      latency_ms: prefillMs,
      probe: {
        skipped_count: probe.skippedCount,
        attn_kept_ratio_actual: probe.keptRatios.length
          ? probe.keptRatios.reduce((a, b) => a + b, 0) / probe.keptRatios.length
          : 1.0,
        kv_seq_len: probe.kvSeqLen,
        kv_evicted_total: probe.kvEvictedTotal,
      },
      sampling,
    };

    // PHASE 2: DECODE
    for (step = 1; step < maxNewTokens; step++) {
      if (signal?.aborted) return;
      const ts = performance.now();
      probe.skippedCount = 0;
      probe.keptRatios = [];

      logits = await this._forwardOneToken(
        tokenId,
        promptIds.length + step - 1,
        "decode",
        kvCache,
        cfg,
        rng,
        probe
      );
      const stepMs = Number((performance.now() - ts).toFixed(1));

      ({ tokenId, sampling } = this._sample(logits, generatedIds, cfg, rng));
      if (eosSet.has(tokenId)) break;

      generatedIds.push(tokenId);
      full = this.tokenizer.decode(generatedIds, true).replace(/\uFFFD+$/g, "");
      delta = full.slice(prevDecoded.length);
      prevDecoded = full;

      yield {
        type: "token",
        step,
        phase: "decode",
        delta,
        latency_ms: stepMs,
        probe: {
          skipped_count: probe.skippedCount,
          attn_kept_ratio_actual: probe.keptRatios.length
            ? probe.keptRatios.reduce((a, b) => a + b, 0) / probe.keptRatios.length
            : 1.0,
          kv_seq_len: probe.kvSeqLen,
          kv_evicted_total: probe.kvEvictedTotal,
        },
        sampling,
      };
    }

    yield { type: "done", text: prevDecoded, total_tokens: generatedIds.length, prefill_ms: prefillMs };
  }
}
