/**
 * Pure-browser Hugging Face safetensors loader with Cache API persistence.
 */

const CACHE_NAME = "drunkengpt-weights-v1";

export async function fetchWithCache(url, onProgress) {
  const cache = "caches" in self ? await caches.open(CACHE_NAME) : null;
  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const buf = await cached.arrayBuffer();
      if (onProgress) onProgress(buf.byteLength, buf.byteLength, true);
      return buf;
    }
  }

  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
  }

  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = await resp.arrayBuffer();
    if (onProgress) onProgress(buf.byteLength, buf.byteLength, false);
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0), { headers: { "content-type": "application/octet-stream" } }));
      } catch (_) {}
    }
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, total, false);
  }

  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }

  if (cache) {
    try {
      await cache.put(url, new Response(out.buffer.slice(0), { headers: { "content-type": "application/octet-stream" } }));
    } catch (_) {}
  }
  return out.buffer;
}

export async function fetchJsonWithCache(url) {
  const buf = await fetchWithCache(url);
  return JSON.parse(new TextDecoder("utf-8").decode(buf));
}

export function parseSafetensors(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  // Header length is a little-endian uint64 (safe to read low 32 bits for <4GB header)
  const headerLen = Number(view.getBigUint64(0, true));
  const headerBytes = new Uint8Array(arrayBuffer, 8, headerLen);
  const header = JSON.parse(new TextDecoder("utf-8").decode(headerBytes));
  const dataOffset = 8 + headerLen;

  const tensors = new Map();
  for (const [name, meta] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const [start, end] = meta.data_offsets;
    const byteStart = dataOffset + start;
    const byteLen = end - start;
    tensors.set(name, {
      dtype: meta.dtype,
      shape: meta.shape,
      byteStart,
      byteLen,
      buffer: arrayBuffer,
    });
  }
  return tensors;
}

/** Convert a BF16 tensor slice to Float32Array (used for 1D RMSNorm weights & embedding rows). */
export function bf16SliceToF32(buffer, byteStart, numElements) {
  const u16 = new Uint16Array(buffer, byteStart, numElements);
  const u32 = new Uint32Array(numElements);
  for (let i = 0; i < numElements; i++) {
    u32[i] = u16[i] << 16;
  }
  return new Float32Array(u32.buffer);
}

/** Return a Uint32Array view of packed BF16 pairs for WebGPU storage buffers. */
export function getPackedBf16U32(tensorMeta) {
  const { buffer, byteStart, byteLen } = tensorMeta;
  if (byteStart % 4 === 0 && byteLen % 4 === 0) {
    return new Uint32Array(buffer, byteStart, byteLen / 4);
  }
  // Copy into aligned buffer if unaligned
  const alignedLen = Math.ceil(byteLen / 4) * 4;
  const copy = new Uint8Array(alignedLen);
  copy.set(new Uint8Array(buffer, byteStart, byteLen));
  return new Uint32Array(copy.buffer);
}
