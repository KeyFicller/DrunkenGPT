/**
 * Fast BF16-packed Matrix-Vector Engine (WebGPU WGSL with automatic CPU fallback).
 * Computes y[outDim] = W[outDim, inDim] @ x[inDim] where W is stored as packed BF16 pairs in u32.
 */

const MATVEC_WGSL = /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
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
  let row = wg_id.x;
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

  // Tree reduction across 64 threads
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
    this.weights = new Map(); // name -> { rows, cols, gpuBuf, cpuU32, paramBuf, outBuf, readBuf }
    this.xBuffers = new Map(); // cols -> GPUBuffer
  }

  async init() {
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
      const maxBuf = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 512 * 1024 * 1024);
      this.device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: maxBuf,
          maxBufferSize: maxBuf,
        },
      });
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
      this.weights.set(name, { rows, cols, cpuU32: packedU32 });
      return;
    }
    const dev = this.device;
    const gpuBuf = dev.createBuffer({
      size: packedU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(gpuBuf, 0, packedU32);

    const paramBuf = dev.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(paramBuf, 0, new Uint32Array([rows, cols, 0, 0]));

    const outBuf = dev.createBuffer({
      size: rows * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = dev.createBuffer({
      size: rows * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const xBuf = this._getXBuffer(cols);

    const bindGroup = dev.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramBuf } },
        { binding: 1, resource: { buffer: gpuBuf } },
        { binding: 2, resource: { buffer: xBuf } },
        { binding: 3, resource: { buffer: outBuf } },
      ],
    });

    this.weights.set(name, { rows, cols, xBuf, outBuf, readBuf, bindGroup });
  }

  /** Run one or more matvecs sharing the same input vector `x` in a single GPU submit! */
  async matvecBatch(names, xFloat32) {
    if (this.mode !== "webgpu") {
      return names.map(name => this._cpuMatvec(name, xFloat32));
    }

    const first = this.weights.get(names[0]);
    this.device.queue.writeBuffer(first.xBuf, 0, xFloat32);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    for (const name of names) {
      const w = this.weights.get(name);
      pass.setBindGroup(0, w.bindGroup);
      pass.dispatchWorkgroups(w.rows);
    }
    pass.end();

    for (const name of names) {
      const w = this.weights.get(name);
      enc.copyBufferToBuffer(w.outBuf, 0, w.readBuf, 0, w.rows * 4);
    }
    this.device.queue.submit([enc.finish()]);

    const results = [];
    await Promise.all(names.map(name => this.weights.get(name).readBuf.mapAsync(GPUMapMode.READ)));
    for (const name of names) {
      const w = this.weights.get(name);
      const copy = new Float32Array(w.readBuf.getMappedRange()).slice();
      w.readBuf.unmap();
      results.push(copy);
    }
    return results;
  }

  async matvec(name, xFloat32) {
    const [res] = await this.matvecBatch([name], xFloat32);
    return res;
  }

  _cpuMatvec(name, x) {
    const { rows, cols, cpuU32 } = this.weights.get(name);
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
