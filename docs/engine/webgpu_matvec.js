/**
 * High-speed BF16-packed Matrix-Vector & Fused SwiGLU Engine (WebGPU WGSL + fast LUT CPU fallback).
 * - 128-thread workgroups with 2D dispatch & automatic row-chunking (< 96 MB per binding)
 * - Fused GPU SwiGLU (gate + up -> silu(gate) * up -> down) in a single command submit
 * - Precomputed 65536-entry BF16->F32 LUT for 4x-6x faster CPU fallback
 */

const WG_X_LIMIT = 32768;
const MAX_CHUNK_BYTES = 96 * 1024 * 1024;

// Precomputed BF16 -> Float32 lookup table (256 KB) for fast CPU fallback
let BF16_LUT = null;
function getBf16Lut() {
  if (BF16_LUT) return BF16_LUT;
  const u32 = new Uint32Array(65536);
  for (let i = 0; i < 65536; i++) u32[i] = i << 16;
  BF16_LUT = new Float32Array(u32.buffer);
  return BF16_LUT;
}

const MATVEC_WGSL = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  x_stride: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_packed: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_vec: array<f32>;

var<workgroup> partial: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wg_id.y * params.x_stride + wg_id.x;
  if (row >= params.rows) { return; }

  let pairs = params.cols >> 1u;
  let row_base = row * pairs;
  var acc: f32 = 0.0;

  var p = lid.x;
  while (p < pairs) {
    let packed = w_packed[row_base + p];
    let w0 = bitcast<f32>((packed & 0xFFFFu) << 16u);
    let w1 = bitcast<f32>(packed & 0xFFFF0000u);
    let c = p << 1u;
    acc = fma(w0, x_vec[c], acc);
    acc = fma(w1, x_vec[c + 1u], acc);
    p = p + 128u;
  }

  partial[lid.x] = acc;
  workgroupBarrier();

  for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
    if (lid.x < stride) {
      partial[lid.x] = partial[lid.x] + partial[lid.x + stride];
    }
    workgroupBarrier();
  }

  if (lid.x == 0u) {
    y_vec[row] = partial[0];
  }
}
`;

const SWIGLU_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gate_vec: array<f32>;
@group(0) @binding(1) var<storage, read> up_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_vec: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&out_vec)) { return; }
  let g = gate_vec[i];
  out_vec[i] = (g / (1.0 + exp(-g))) * up_vec[i];
}
`;

export class MatVecBackend {
  constructor() {
    this.mode = "cpu";
    this.device = null;
    this.pipeline = null;
    this.swigluPipeline = null;
    this.weights = new Map();
    this.xBuffers = new Map();
    this.swigluGroups = new Map(); // layerPrefix -> bindGroup
    this.maxBindingBytes = MAX_CHUNK_BYTES;
  }

  async init() {
    if (this.device) return this.mode;
    if (!("gpu" in navigator)) {
      this.mode = "cpu";
      return this.mode;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) {
        this.mode = "cpu";
        return this.mode;
      }
      this.device = await adapter.requestDevice();
      const devMax = this.device.limits?.maxStorageBufferBindingSize || 134217728;
      this.maxBindingBytes = Math.min(MAX_CHUNK_BYTES, Math.floor(devMax * 0.85));
      this.pipeline = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: this.device.createShaderModule({ code: MATVEC_WGSL }), entryPoint: "main" },
      });
      this.swigluPipeline = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: this.device.createShaderModule({ code: SWIGLU_WGSL }), entryPoint: "main" },
      });
      this.mode = "webgpu";
    } catch (_) {
      this.mode = "cpu";
    }
    return this.mode;
  }

  clearWeights() {
    if (this.mode === "webgpu") {
      for (const entry of this.weights.values()) {
        for (const ch of entry.chunks) {
          ch.gpuBuf?.destroy();
          ch.paramBuf?.destroy();
          ch.outBuf?.destroy();
          ch.readBuf?.destroy();
        }
      }
      for (const buf of this.xBuffers.values()) buf.destroy();
      this.xBuffers.clear();
      this.swigluGroups.clear();
    }
    this.weights.clear();
  }

  _getXBuffer(cols) {
    if (!this.xBuffers.has(cols)) {
      const buf = this.device.createBuffer({
        size: cols * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.xBuffers.set(cols, buf);
    }
    return this.xBuffers.get(cols);
  }

  registerWeight(name, rows, cols, packedU32) {
    if (this.mode !== "webgpu") {
      this.weights.set(name, { rows, cols, chunks: [{ rows, cpuU32: packedU32 }] });
      return;
    }

    const rowBytes = cols * 2;
    const maxRowsPerChunk = Math.max(1, Math.floor(this.maxBindingBytes / rowBytes));
    const pairsPerRow = cols / 2;
    const chunks = [];
    const dev = this.device;
    const xBuf = this._getXBuffer(cols);

    for (let rStart = 0; rStart < rows; rStart += maxRowsPerChunk) {
      const chunkRows = Math.min(maxRowsPerChunk, rows - rStart);
      const u32Start = rStart * pairsPerRow;
      const u32Len = chunkRows * pairsPerRow;
      const slice = packedU32.subarray(u32Start, u32Start + u32Len);

      const gpuBuf = dev.createBuffer({
        size: slice.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      dev.queue.writeBuffer(gpuBuf, 0, slice);

      const paramBuf = dev.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      dev.queue.writeBuffer(paramBuf, 0, new Uint32Array([chunkRows, cols, WG_X_LIMIT, 0]));

      const outBuf = dev.createBuffer({
        size: chunkRows * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const readBuf = dev.createBuffer({
        size: chunkRows * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const bindGroup = dev.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramBuf } },
          { binding: 1, resource: { buffer: gpuBuf } },
          { binding: 2, resource: { buffer: xBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      });

      chunks.push({ rows: chunkRows, xBuf, gpuBuf, paramBuf, outBuf, readBuf, bindGroup });
    }

    this.weights.set(name, { rows, cols, chunks });
  }

  /** Pre-bind GPU SwiGLU bridge: gate.outBuf + up.outBuf -> down.xBuf (zero CPU round-trip!) */
  registerFusedMlp(layerPrefix) {
    if (this.mode !== "webgpu") return;
    const gate = this.weights.get(`${layerPrefix}.mlp.gate_proj`);
    const up = this.weights.get(`${layerPrefix}.mlp.up_proj`);
    const down = this.weights.get(`${layerPrefix}.mlp.down_proj`);
    if (!gate || !up || !down || gate.chunks.length > 1 || up.chunks.length > 1 || down.chunks.length > 1) return;

    const bg = this.device.createBindGroup({
      layout: this.swigluPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: gate.chunks[0].outBuf } },
        { binding: 1, resource: { buffer: up.chunks[0].outBuf } },
        { binding: 2, resource: { buffer: down.chunks[0].xBuf } },
      ],
    });
    this.swigluGroups.set(layerPrefix, { bg, interSize: gate.rows, gate, up, down });
  }

  /** Run gate_proj + up_proj -> SwiGLU -> down_proj in ONE single GPU submit! */
  async fusedSwiGluMlp(layerPrefix, normed2) {
    if (this.mode !== "webgpu" || !this.swigluGroups.has(layerPrefix)) {
      const [gate, up] = await this.matvecBatch([`${layerPrefix}.mlp.gate_proj`, `${layerPrefix}.mlp.up_proj`], normed2);
      const inter = new Float32Array(gate.length);
      for (let i = 0; i < gate.length; i++) {
        const g = gate[i];
        inter[i] = (g / (1.0 + Math.exp(-g))) * up[i];
      }
      return await this.matvec(`${layerPrefix}.mlp.down_proj`, inter);
    }

    const { bg, interSize, gate, up, down } = this.swigluGroups.get(layerPrefix);
    this.device.queue.writeBuffer(gate.chunks[0].xBuf, 0, normed2);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();

    // 1. gate_proj & up_proj
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, gate.chunks[0].bindGroup);
    pass.dispatchWorkgroups(gate.rows, 1);
    pass.setBindGroup(0, up.chunks[0].bindGroup);
    pass.dispatchWorkgroups(up.rows, 1);

    // 2. SwiGLU directly into down_proj's input xBuf
    pass.setPipeline(this.swigluPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(interSize / 128), 1);

    // 3. down_proj
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, down.chunks[0].bindGroup);
    pass.dispatchWorkgroups(down.rows, 1);
    pass.end();

    const ch = down.chunks[0];
    enc.copyBufferToBuffer(ch.outBuf, 0, ch.readBuf, 0, ch.rows * 4);
    this.device.queue.submit([enc.finish()]);

    await ch.readBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(ch.readBuf.getMappedRange()).slice();
    ch.readBuf.unmap();
    return out;
  }

  async matvecBatch(names, xFloat32) {
    if (this.mode !== "webgpu") {
      return names.map(name => this._cpuMatvec(name, xFloat32));
    }

    const first = this.weights.get(names[0]);
    this.device.queue.writeBuffer(first.chunks[0].xBuf, 0, xFloat32);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);

    const allChunks = [];
    for (const name of names) {
      const w = this.weights.get(name);
      for (const ch of w.chunks) {
        pass.setBindGroup(0, ch.bindGroup);
        const gx = Math.min(ch.rows, WG_X_LIMIT);
        const gy = Math.ceil(ch.rows / WG_X_LIMIT);
        pass.dispatchWorkgroups(gx, gy);
        allChunks.push(ch);
      }
    }
    pass.end();

    for (const ch of allChunks) {
      enc.copyBufferToBuffer(ch.outBuf, 0, ch.readBuf, 0, ch.rows * 4);
    }
    this.device.queue.submit([enc.finish()]);

    await Promise.all(allChunks.map(ch => ch.readBuf.mapAsync(GPUMapMode.READ)));

    const results = [];
    for (const name of names) {
      const w = this.weights.get(name);
      if (w.chunks.length === 1) {
        const ch = w.chunks[0];
        const copy = new Float32Array(ch.readBuf.getMappedRange()).slice();
        ch.readBuf.unmap();
        results.push(copy);
      } else {
        const combined = new Float32Array(w.rows);
        let offset = 0;
        for (const ch of w.chunks) {
          const view = new Float32Array(ch.readBuf.getMappedRange());
          combined.set(view, offset);
          offset += ch.rows;
          ch.readBuf.unmap();
        }
        results.push(combined);
      }
    }
    return results;
  }

  async matvec(name, xFloat32) {
    const [res] = await this.matvecBatch([name], xFloat32);
    return res;
  }

  _cpuMatvec(name, x) {
    const { rows, cols, chunks } = this.weights.get(name);
    const cpuU32 = chunks[0].cpuU32;
    const lut = getBf16Lut();
    const out = new Float32Array(rows);
    const pairs = cols >> 1;

    for (let r = 0; r < rows; r++) {
      let acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
      const base = r * pairs;
      let p = 0;
      const limit = pairs - 3;
      for (; p < limit; p += 4) {
        const c = p << 1;
        const p0 = cpuU32[base + p];
        const p1 = cpuU32[base + p + 1];
        const p2 = cpuU32[base + p + 2];
        const p3 = cpuU32[base + p + 3];
        acc0 += lut[p0 & 0xffff] * x[c] + lut[p0 >>> 16] * x[c + 1];
        acc1 += lut[p1 & 0xffff] * x[c + 2] + lut[p1 >>> 16] * x[c + 3];
        acc2 += lut[p2 & 0xffff] * x[c + 4] + lut[p2 >>> 16] * x[c + 5];
        acc3 += lut[p3 & 0xffff] * x[c + 6] + lut[p3 >>> 16] * x[c + 7];
      }
      let acc = acc0 + acc1 + acc2 + acc3;
      for (; p < pairs; p++) {
        const packed = cpuU32[base + p];
        const c = p << 1;
        acc += lut[packed & 0xffff] * x[c] + lut[packed >>> 16] * x[c + 1];
      }
      out[r] = acc;
    }
    return out;
  }
}
