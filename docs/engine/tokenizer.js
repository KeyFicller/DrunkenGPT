/**
 * Minimal GPT-2 Byte-Level BPE Tokenizer compatible with Hugging Face tokenizer.json
 * (works with SmolLM2, Qwen2, GPT-2, etc.).
 */

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Map();
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    b2u.set(bs[i], ch);
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
}

const { b2u: BYTE_TO_CHAR, u2b: CHAR_TO_BYTE } = bytesToUnicode();
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder("utf-8", { fatal: false });

export class BPETokenizer {
  constructor(tokenizerJson) {
    this.vocab = tokenizerJson.model.vocab;
    this.idToToken = new Array(Object.keys(this.vocab).length);
    for (const [tok, id] of Object.entries(this.vocab)) {
      this.idToToken[id] = tok;
    }

    this.addedTokens = new Map();
    this.specialIds = new Set();
    for (const entry of tokenizerJson.added_tokens || []) {
      this.addedTokens.set(entry.content, entry.id);
      this.idToToken[entry.id] = entry.content;
      if (entry.special) this.specialIds.add(entry.id);
    }

    this.merges = new Map();
    const rawMerges = tokenizerJson.model.merges || [];
    for (let i = 0; i < rawMerges.length; i++) {
      const m = rawMerges[i];
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.merges.set(key, i);
    }

    this.bpeCache = new Map();
    // Standard GPT-2/Llama pre-tokenization pattern
    this.pat = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  }

  _bpe(token) {
    if (this.bpeCache.has(token)) return this.bpeCache.get(token);
    let word = Array.from(token);
    if (word.length <= 1) return word;

    while (true) {
      let bestPair = null;
      let bestRank = Infinity;
      for (let i = 0; i < word.length - 1; i++) {
        const pair = `${word[i]} ${word[i + 1]}`;
        const rank = this.merges.get(pair);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [word[i], word[i + 1]];
        }
      }
      if (!bestPair) break;

      const [first, second] = bestPair;
      const nextWord = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          nextWord.push(first + second);
          i += 2;
        } else {
          nextWord.push(word[i]);
          i += 1;
        }
      }
      word = nextWord;
      if (word.length === 1) break;
    }

    this.bpeCache.set(token, word);
    return word;
  }

  encode(text) {
    const ids = [];
    // Split on added special tokens first
    const specials = Array.from(this.addedTokens.keys()).sort((a, b) => b.length - a.length);
    const escaped = specials.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const splitRe = escaped.length ? new RegExp(`(${escaped.join("|")})`, "g") : null;
    const segments = splitRe ? text.split(splitRe) : [text];

    for (const seg of segments) {
      if (!seg) continue;
      if (this.addedTokens.has(seg)) {
        ids.push(this.addedTokens.get(seg));
        continue;
      }
      const matches = seg.match(this.pat) || [];
      for (const m of matches) {
        const bytes = UTF8_ENC.encode(m);
        let mapped = "";
        for (let i = 0; i < bytes.length; i++) {
          mapped += BYTE_TO_CHAR.get(bytes[i]);
        }
        const bpeToks = this._bpe(mapped);
        for (const bt of bpeToks) {
          const id = this.vocab[bt];
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decode(ids, skipSpecial = true) {
    const bytes = [];
    for (const id of ids) {
      if (skipSpecial && this.specialIds.has(id)) continue;
      const tok = this.idToToken[id];
      if (!tok) continue;
      if (this.specialIds.has(id)) {
        const enc = UTF8_ENC.encode(tok);
        for (let i = 0; i < enc.length; i++) bytes.push(enc[i]);
        continue;
      }
      for (const ch of tok) {
        const b = CHAR_TO_BYTE.get(ch);
        if (b !== undefined) bytes.push(b);
      }
    }
    return UTF8_DEC.decode(new Uint8Array(bytes));
  }

  formatChatML(prompt) {
    return `<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
  }
}
