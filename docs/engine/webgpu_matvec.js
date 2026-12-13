/**
 * Fast BF16-packed Matrix-Vector Engine (WebGPU WGSL with automatic CPU fallback).
 * Supports 2D workgroup dispatch and automatic row-chunking for large matrices
 * (e.g., Qwen2.5 151,936-vocab lm_head) so every storage buffer stays under 128 MB.
 */

const WG_X_LIMIT = 32768;
const MAX_CHUNK_BYTES = 96 * 1024 * 1024; // Safe below default 128 MB WebGPU binding limit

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

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wg_id.y * params.x_stride + wg_id.x;
  if (row >= params.rows) { return; }

  let cols = params.cols;
  let pairs = cols / 2u;
  let row_base = row * pairs;
  var acc: f32 = 0.0;

  var p = lid.x;
  while (p < pairs) {
    let packed = w_packed[row_base + p];
    let w0 = bitcast<f32>((packed & 0xFFFFu) << 16u);
    let w1 = bitcast<f32>(packed & 0xFFFF0000u);
    let c = p * 2u;
    acc = acc + w0 * x_vec[c] + w1 * x_vec[c + 1u];
    p = p + 64u;
  }

  partial[lid.x] = acc;
  workgroupBarrier();

  for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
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

export class MatVecBackend {
  constructor() {
    this.mode = "cpu";
    this.device = null;
    this.pipeline = null;
    this.weights = new Map(); // name -> { rows, cols, chunks: [...] }
    this.xBuffers = new Map();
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
      const maxBuf = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 256 * 1024 * 1024);
      this.device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: maxBuf,
          maxBufferSize: maxBuf,
        },
      });
      this.maxBindingBytes = Math.min(MAX_CHUNK_BYTES, Math.floor(maxBuf * 0.85));
      const module = this.device.createShaderModule({ code: MATVEC_WGSL });
      this.pipeline = this.device.createComputePipeline({
        layout: "auto",
        compute: { module, entryPoint: "main" },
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

    const rowBytes = cols * 2; // 2 bytes per BF16 element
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
    const out = new Float32Array(rows);
    const pairs = cols >> 1;
    const f32Tmp = new Float32Array(2);
    const u32Tmp = new Uint32Array(f32Tmp.buffer);

    for (let r = 0; r < rows; r++) {
      let acc = 0.0;
      const base = r * pairs;
      for (let p = 0; p < pairs; p++) {
        const packed = cpuU32[base + p];
        u32Tmp[0] = (packed & 0xffff) << 16;
        u32Tmp[1] = packed & 0xffff0000;
        const c = p << 1;
        acc += f32Tmp[0] * x[c] + f32Tmp[1] * x[c + 1];
      }
      out[r] = acc;
    }
    return out;
  }
}
