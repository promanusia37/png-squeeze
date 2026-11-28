// png-squeeze: a lossless PNG re-encoder for 1280x720 screenshots.
//
// Strategy, per image:
//   1. Decode the stored RGBA PNG.
//   2. Reduce the colour form: palette (<=256 colours, transparent entries first),
//      grey / grey+alpha, RGB / RGBA, or a tRNS key when one transparent value
//      covers every non-opaque pixel. Pick the form by screening.
//   3. Pick each row's filter (None/Sub/Up/Average/Paeth) by a screen: fixed
//      choices, the minimum-sum heuristic, a fewest-pairs heuristic, and a
//      brute-force choice that weighs each trial row by its real deflate size
//      against the 32 KiB written before it.
//   4. Deflate the winner with the smallest of several encoders: zlib level 9
//      (default / filtered / memLevel 9) and a custom lazy-matching deflater
//      with per-block dynamic Huffman codes. The custom stream is verified by
//      round-tripping it before it is used.
//   5. Write the PNG with only IHDR / PLTE / tRNS / IDAT / IEND, bit depth 8,
//      non-interlaced. The finished file is decoded again and compared pixel
//      for pixel; any mismatch falls back to the input's own stored PNG.
//
// Everything is deterministic: every decision comes from the image bytes alone.
// No clock, no randomness, no network, no files outside /input and /output.

import { deflateSync, inflateSync, inflateRawSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const WIDTH = 1280;
const HEIGHT = 720;
const WINDOW = 32768;

// ---------------------------------------------------------------------------
// Checksums and PNG chunk writing
// ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks) {
  let size = 8;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------------------
// PNG decoding (any accepted colour type, bit depth 8, non-interlaced)
// ---------------------------------------------------------------------------

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePng(bytes) {
  if (bytes.length < 8) throw new Error('short file');
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  let palette = null;
  let trns = null;
  const idat = [];
  while (at + 12 <= bytes.length) {
    const len = (bytes[at] << 24) | (bytes[at + 1] << 16) | (bytes[at + 2] << 8) | bytes[at + 3];
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      const v = new DataView(data.buffer, data.byteOffset, 13);
      width = v.getUint32(0);
      height = v.getUint32(4);
      colourType = data[9];
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    at += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = palette[e * 3];
      rgba[d + 1] = palette[e * 3 + 1];
      rgba[d + 2] = palette[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Image analysis: opacity, greyness, colour census, transparent key
// ---------------------------------------------------------------------------

function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const word = (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
      const k = counts.get(word);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(word, 1);
      } else counts.set(word, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [];
    for (const [word, count] of counts) {
      colours.push({
        r: word & 255,
        g: (word >>> 8) & 255,
        b: (word >>> 16) & 255,
        a: (word >>> 24) & 255,
        word,
        count,
      });
    }
  }
  return { opaque, grey, colours };
}

// The one fully transparent value the image may key by tRNS instead of an
// alpha channel: every pixel opaque or that exact value at alpha 0, and no
// opaque pixel of the same value. Null when there is none.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Colour forms
// ---------------------------------------------------------------------------

function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const word = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
    indices[i] = index.get(word);
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push({ ...paletteForm(rgba, colours, 'count'), filters: [0] });
    forms.push({ ...paletteForm(rgba, colours, 'luminance'), filters: [0, 'minsum', 'brute'] });
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({
    colourType: ct,
    bpp,
    samples: samplesOf(rgba, ct),
    plte: null,
    trns,
    filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'],
  });
  return forms;
}

const chunkBytes = (form) =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// ---------------------------------------------------------------------------
// Row filters and filter choice
// ---------------------------------------------------------------------------

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// Filter every row of `samples` by `choice` into a fresh raw buffer.
// choice: a fixed type 0..4, 'minsum', 'pairs' or 'brute' (each trial row
// weighed by its real deflate size against the 32 KiB written before it).
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trial.push(row);
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - 32768), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else {
        cost = deflateSync(trial[t], before.length === 0
          ? { level: 4, memLevel: 9 }
          : { level: 4, memLevel: 9, dictionary: before }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// Screen every form and filter choice by zlib level 6; keep the winner's
// filtered bytes. Returns { form, raw, bytes }.
function screen(rgba, width, height) {
  let best = null;
  for (const form of formsOf(rgba)) {
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const z = deflateSync(data, { level: 6, memLevel: 8 });
      const bytes = z.length + chunks;
      if (best === null || bytes < best.bytes) best = { form, raw: data, bytes };
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Custom DEFLATE: lazy matching with hash chains, per-block Huffman codes
// ---------------------------------------------------------------------------

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Length code, extra bits and extra value for every match length 3..258.
const LEN_SYM = new Int16Array(259);
const LEN_EBITS = new Int16Array(259);
const LEN_EVAL = new Int16Array(259);
for (let l = 3; l <= 258; l++) {
  let idx = 0;
  while (idx + 1 < 29 && LEN_BASE[idx + 1] <= l) idx++;
  LEN_SYM[l] = 257 + idx;
  LEN_EBITS[l] = LEN_EXTRA[idx];
  LEN_EVAL[l] = l - LEN_BASE[idx];
}
// Distance code, extra bits and extra value for every distance 1..32768.
const DIST_SYM = new Int16Array(32769);
const DIST_EBITS = new Int16Array(32769);
const DIST_EVAL = new Int16Array(32769);
for (let d = 1; d <= 32768; d++) {
  let idx = 0;
  while (idx + 1 < 30 && DIST_BASE[idx + 1] <= d) idx++;
  DIST_SYM[d] = idx;
  DIST_EBITS[d] = DIST_EXTRA[idx];
  DIST_EVAL[d] = d - DIST_BASE[idx];
}
// Match length for a length symbol (the base length; extra bits add the rest).
const LEN_OF_SYM = new Int16Array(286);
for (let l = 3; l <= 258; l++) LEN_OF_SYM[LEN_SYM[l]] = LEN_BASE[LEN_SYM[l] - 257];

// Fixed Huffman lengths (RFC 1951 section 3.2.6).
function fixedLitLen(sym) {
  if (sym <= 143) return 8;
  if (sym <= 255) return 9;
  if (sym <= 279) return 7;
  return 8;
}
function fixedLitCode(sym) {
  if (sym <= 143) return 0x30 + sym;
  if (sym <= 255) return 0x190 + (sym - 144);
  if (sym <= 279) return sym - 256;
  return 0xc0 + (sym - 280);
}

// Canonical Huffman codes from code lengths (0 = unused).
function canonicalCodes(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Int32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Int32Array(maxLen + 2);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) {
    code = (code + blCount[b - 1]) << 1;
    nextCode[b] = code;
  }
  const codes = new Int32Array(lengths.length).fill(-1);
  for (let s = 0; s < lengths.length; s++) {
    const l = lengths[s];
    if (l > 0) codes[s] = nextCode[l]++;
  }
  return codes;
}

// Optimal code lengths for `freq` (a frequency table), capped at maxLen.
// Builds an unrestricted Huffman tree; when a code runs over maxLen, the
// length counts are repaired (a leaf moves down one step per overflow pair)
// and the lengths are reassigned by frequency. The result is verified to be
// a complete code; anything else falls back to a flat complete code.
function buildLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Int16Array(n);
  let used = 0;
  let onlySym = -1;
  for (let i = 0; i < n; i++) {
    if (freq[i] > 0) {
      used++;
      onlySym = i;
    }
  }
  if (used === 0) return lengths;
  if (used === 1) {
    lengths[onlySym] = 1;
    return lengths;
  }
  // Huffman tree by a min-heap of node ids; leaves 0..n-1, internals n...
  const maxNodes = 2 * n;
  const nodeFreq = new Float64Array(maxNodes);
  const left = new Int32Array(maxNodes).fill(-1);
  const right = new Int32Array(maxNodes).fill(-1);
  for (let i = 0; i < n; i++) nodeFreq[i] = freq[i];
  const heap = [];
  const less = (a, b) => nodeFreq[a] < nodeFreq[b] || (nodeFreq[a] === nodeFreq[b] && a < b);
  const pushHeap = (id) => {
    heap.push(id);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const t = heap[i];
      heap[i] = heap[p];
      heap[p] = t;
      i = p;
    }
  };
  const popHeap = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && less(heap[l], heap[m])) m = l;
        if (r < heap.length && less(heap[r], heap[m])) m = r;
        if (m === i) break;
        const t = heap[i];
        heap[i] = heap[m];
        heap[m] = t;
        i = m;
      }
    }
    return top;
  };
  for (let i = 0; i < n; i++) if (freq[i] > 0) pushHeap(i);
  let next = n;
  while (heap.length > 1) {
    const a = popHeap();
    const b = popHeap();
    left[next] = a;
    right[next] = b;
    nodeFreq[next] = nodeFreq[a] + nodeFreq[b];
    pushHeap(next);
    next++;
  }
  const root = heap[0];
  // Depths by a stack walk.
  const stack = [[root, 0]];
  while (stack.length > 0) {
    const [node, depth] = stack.pop();
    if (node < n) lengths[node] = depth;
    else {
      stack.push([left[node], depth + 1]);
      stack.push([right[node], depth + 1]);
    }
  }
  // Length counts, with over-long codes clamped to maxLen; overflow counts
  // the leaves deeper than maxLen.
  const blCount = new Int32Array(maxLen + 1);
  let overflow = 0;
  for (let i = 0; i < n; i++) {
    const d = lengths[i];
    if (d === 0) continue;
    if (d > maxLen) {
      blCount[maxLen]++;
      overflow++;
    } else blCount[d]++;
  }
  if (overflow > 0) {
    // Move one leaf down the tree per overflow pair: a leaf at the deepest
    // non-empty length below maxLen gives up its place to two leaves one
    // step deeper, and one overflow leaf leaves the maxLen bucket.
    do {
      let bits = maxLen - 1;
      while (bits > 0 && blCount[bits] === 0) bits--;
      if (bits === 0) break;
      blCount[bits]--;
      blCount[bits + 1] += 2;
      blCount[maxLen]--;
      overflow -= 2;
    } while (overflow > 0);
    // Reassign the lengths by frequency: most frequent first.
    const syms = [];
    for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
    syms.sort((a, b) => freq[b] - freq[a] || a - b);
    let idx = 0;
    let ok = true;
    for (let b = 1; b <= maxLen; b++) {
      for (let k = 0; k < blCount[b]; k++) {
        if (idx >= syms.length) {
          ok = false;
          break;
        }
        lengths[syms[idx++]] = b;
      }
      if (!ok) break;
    }
    if (!ok || idx !== syms.length) return flatLengths(freq, maxLen);
  }
  // Verify: the lengths must form a complete code, Kraft sum exactly 1.
  let kraft = 0;
  for (let i = 0; i < n; i++) {
    if (lengths[i] > 0) {
      if (lengths[i] > maxLen) return flatLengths(freq, maxLen);
      kraft += 1 << (maxLen - lengths[i]);
    }
  }
  if (kraft !== 1 << maxLen) return flatLengths(freq, maxLen);
  return lengths;
}

// A complete code for `freq` with max length maxLen, used only when the
// Huffman tree cannot be repaired: the used symbols, most frequent first,
// get lengths L-1 then L, where L = ceil(log2(used)).
function flatLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Int16Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  const used = syms.length;
  if (used === 0) return lengths;
  if (used === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  let L = 1;
  while ((1 << L) < used) L++;
  if (L > maxLen) L = maxLen;
  syms.sort((a, b) => freq[b] - freq[a] || a - b);
  const short = (1 << L) - used;
  for (let i = 0; i < syms.length; i++) lengths[syms[i]] = i < short ? L - 1 : L;
  return lengths;
}

// Bit writer: bits go in least-significant-bit first; a Huffman code is
// written most-significant bit first (its bits reversed into the stream).
class BitWriter {
  constructor(capacity) {
    this.buf = new Uint8Array(capacity);
    this.pos = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }
  putBits(value, count) {
    this.bitBuf |= (value & ((1 << count) - 1)) << this.bitCnt;
    this.bitCnt += count;
    while (this.bitCnt >= 8) {
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  writeCode(code, len) {
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >> i) & 1);
    this.putBits(rev, len);
  }
  flush() {
    if (this.bitCnt > 0) {
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
  }
  bytes() {
    return this.buf.subarray(0, this.pos);
  }
}

// ---------------------------------------------------------------------------
// LZ77 tokenisation with hash chains and lazy matching
// ---------------------------------------------------------------------------

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;

function hash3(data, i) {
  const v = (((data[i] << 8) | data[i + 1]) << 8) | data[i + 2];
  return (Math.imul(v, 2654435761) >>> (32 - HASH_BITS)) & HASH_MASK;
}

function insertPos(data, pos, head, prev) {
  const h = hash3(data, pos);
  prev[pos] = head[h];
  head[h] = pos;
}

function findMatch(data, pos, end, minPos, head, prev, chainLimit) {
  const maxLen = Math.min(258, end - pos);
  if (maxLen < 3) return [0, 0];
  const h = hash3(data, pos);
  let j = head[h];
  let bestLen = 2;
  let bestDist = 0;
  let chain = chainLimit;
  while (j >= minPos && chain-- > 0) {
    if (bestLen < maxLen && data[j + bestLen] === data[pos + bestLen]) {
      let l = 0;
      while (l < maxLen && data[j + l] === data[pos + l]) l++;
      if (l > bestLen) {
        bestLen = l;
        bestDist = pos - j;
        if (l >= maxLen) break;
      }
    }
    j = prev[j];
  }
  return bestLen >= 3 ? [bestLen, bestDist] : [0, 0];
}

// Tokenise `data` into parallel arrays: symbol (literal 0..255, length code
// 257..285, or 256 for end of block added later), distance (0 for literals),
// and the byte length each token covers.
function tokenize(data) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  let cap = 1 << 16;
  let tsym = new Int32Array(cap);
  let tdist = new Int32Array(cap);
  let tlen = new Int32Array(cap);
  let ntok = 0;
  const push = (s, d, l) => {
    if (ntok === cap) {
      cap *= 2;
      const ns = new Int32Array(cap);
      ns.set(tsym);
      tsym = ns;
      const nd = new Int32Array(cap);
      nd.set(tdist);
      tdist = nd;
      const nl = new Int32Array(cap);
      nl.set(tlen);
      tlen = nl;
    }
    tsym[ntok] = s;
    tdist[ntok] = d;
    tlen[ntok] = l;
    ntok++;
  };
  let pos = 0;
  let prevLen = 0;
  while (pos < n) {
    let len = 0;
    let dist = 0;
    const minPos = pos > WINDOW ? pos - WINDOW : 0;
    if (pos + 3 <= n) {
      const chain = prevLen >= 32 ? 1024 : 4096;
      const m = findMatch(data, pos, n, minPos, head, prev, chain);
      len = m[0];
      dist = m[1];
    }
    if (len >= 3) {
      // Lazy: a longer match starting one byte later wins over this one.
      let len2 = 0;
      if (len < 32 && pos + 4 <= n) {
        const minPos2 = pos + 1 > WINDOW ? pos + 1 - WINDOW : 0;
        len2 = findMatch(data, pos + 1, n, minPos2, head, prev, prevLen >= 32 ? 1024 : 4096)[0];
      }
      if (len2 > len) {
        push(data[pos], 0, 1);
        if (pos + 3 <= n) insertPos(data, pos, head, prev);
        pos++;
        prevLen = 0;
        continue;
      }
      push(LEN_SYM[len], dist, len);
      for (let k = 0; k < len; k++) {
        if (pos + k + 3 <= n) insertPos(data, pos + k, head, prev);
      }
      pos += len;
      prevLen = len;
    } else {
      push(data[pos], 0, 1);
      if (pos + 3 <= n) insertPos(data, pos, head, prev);
      pos++;
      prevLen = 0;
    }
  }
  return {
    tsym: tsym.subarray(0, ntok),
    tdist: tdist.subarray(0, ntok),
    tlen: tlen.subarray(0, ntok),
  };
}

// Split the token stream into blocks of about 128 KiB of input bytes,
// cutting only on token boundaries (a match may reference data in an
// earlier block, which DEFLATE allows).
const BLOCK_TARGET = 131072;
function splitBlocks(tlen) {
  const blocks = [];
  let start = 0;
  let bytes = 0;
  for (let i = 0; i < tlen.length; i++) {
    bytes += tlen[i];
    if (bytes >= BLOCK_TARGET && i + 1 < tlen.length) {
      blocks.push([start, i + 1]);
      start = i + 1;
      bytes = 0;
    }
  }
  blocks.push([start, tlen.length]);
  return blocks;
}

// RLE-encode a code-length sequence with the 16/17/18 repeat codes.
// Returns { syms, extra } where extra holds the repeat count minus its base.
function rleLengths(seq) {
  const syms = [];
  const extra = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    if (v === 0) {
      let run = 0;
      while (i + run < seq.length && seq[i + run] === 0) run++;
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        syms.push(18);
        extra.push(take - 11);
        r -= take;
      }
      if (r >= 3) {
        syms.push(17);
        extra.push(r - 3);
        r = 0;
      }
      while (r > 0) {
        syms.push(0);
        extra.push(-1);
        r--;
      }
      i += run;
    } else {
      syms.push(v);
      extra.push(-1);
      let run = 1;
      while (i + run < seq.length && seq[i + run] === v) run++;
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        syms.push(16);
        extra.push(take - 3);
        r -= take;
      }
      while (r > 0) {
        syms.push(v);
        extra.push(-1);
        r--;
      }
      i += run;
    }
  }
  return { syms, extra };
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Encode one block of tokens. Computes both a fixed-Huffman and a
// dynamic-Huffman encoding and emits whichever is smaller.
function encodeBlock(out, tsym, tdist, tlen, start, end, last) {
  const litFreq = new Int32Array(286);
  const distFreq = new Int32Array(30);
  for (let i = start; i < end; i++) {
    const s = tsym[i];
    if (s < 256) litFreq[s]++;
    else {
      litFreq[s]++;
      distFreq[DIST_SYM[tdist[i]]]++;
    }
  }
  litFreq[256]++; // end of block
  // A Huffman alphabet needs at least two symbols with a code.
  const ensureTwo = (freq) => {
    let used = 0;
    let first = -1;
    for (let i = 0; i < freq.length; i++) {
      if (freq[i] > 0) {
        used++;
        if (first < 0) first = i;
      }
    }
    if (used === 1) {
      for (let i = 0; i < freq.length; i++) {
        if (i !== first) {
          freq[i] = 1;
          return;
        }
      }
    }
  };
  ensureTwo(litFreq);
  if (distFreq.every((v) => v === 0)) distFreq[0] = 1;
  ensureTwo(distFreq);

  const litLen = buildLengths(litFreq, 15);
  const distLen = buildLengths(distFreq, 15);
  const litCode = canonicalCodes(litLen);
  const distCode = canonicalCodes(distLen);

  // Token bits under fixed and dynamic codes.
  let fixedBits = 3 + 7; // header + end of block (7 bits, fixed code 256)
  let dynBits = 3; // header, before the dynamic header itself
  for (let i = start; i < end; i++) {
    const s = tsym[i];
    if (s < 256) {
      fixedBits += fixedLitLen(s);
      dynBits += litLen[s];
    } else {
      const l = tlen[i];
      const d = tdist[i];
      fixedBits += fixedLitLen(s) + LEN_EBITS[l] + 5 + DIST_EBITS[d];
      dynBits += litLen[s] + LEN_EBITS[l] + distLen[DIST_SYM[d]] + DIST_EBITS[d];
    }
  }
  dynBits += litLen[256];

  // Dynamic header: trim trailing zero lengths, RLE them, build the
  // code-length code.
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLen[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLen[i]);
  const rle = rleLengths(seq);
  const clFreq = new Int32Array(19);
  for (const s of rle.syms) clFreq[s]++;
  ensureTwo(clFreq);
  const clLen = buildLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  dynBits += 5 + 5 + 4 + 3 * hclen;
  for (let i = 0; i < rle.syms.length; i++) {
    const s = rle.syms[i];
    dynBits += clLen[s] + (s === 16 ? 2 : s === 17 ? 3 : s === 18 ? 7 : 0);
  }

  if (fixedBits <= dynBits) {
    out.putBits(last ? 1 : 0, 1);
    out.putBits(1, 2); // BTYPE 01, fixed
    for (let i = start; i < end; i++) {
      const s = tsym[i];
      if (s < 256) {
        out.writeCode(fixedLitCode(s), fixedLitLen(s));
      } else {
        const l = tlen[i];
        const d = tdist[i];
        out.writeCode(fixedLitCode(s), fixedLitLen(s));
        out.putBits(LEN_EVAL[l], LEN_EBITS[l]);
        out.writeCode(DIST_SYM[d], 5);
        out.putBits(DIST_EVAL[d], DIST_EBITS[d]);
      }
    }
    out.writeCode(fixedLitCode(256), 7);
    return;
  }
  out.putBits(last ? 1 : 0, 1);
  out.putBits(2, 2); // BTYPE 10, dynamic
  out.putBits(hlit - 257, 5);
  out.putBits(hdist - 1, 5);
  out.putBits(hclen - 4, 4);
  for (let j = 0; j < hclen; j++) out.putBits(clLen[CL_ORDER[j]], 3);
  for (let i = 0; i < rle.syms.length; i++) {
    const s = rle.syms[i];
    out.writeCode(clCode[s], clLen[s]);
    if (s === 16) out.putBits(rle.extra[i], 2);
    else if (s === 17) out.putBits(rle.extra[i], 3);
    else if (s === 18) out.putBits(rle.extra[i], 7);
  }
  for (let i = start; i < end; i++) {
    const s = tsym[i];
    if (s < 256) {
      out.writeCode(litCode[s], litLen[s]);
    } else {
      const l = tlen[i];
      const d = tdist[i];
      out.writeCode(litCode[s], litLen[s]);
      out.putBits(LEN_EVAL[l], LEN_EBITS[l]);
      out.writeCode(distCode[DIST_SYM[d]], distLen[DIST_SYM[d]]);
      out.putBits(DIST_EVAL[d], DIST_EBITS[d]);
    }
  }
  out.writeCode(litCode[256], litLen[256]);
}

// The raw DEFLATE stream of `data`: a lazy-matching pass gives the cost
// model (each block's token frequencies), then a shortest-path parse
// re-tokenises every block under that model, and the blocks are emitted with
// per-block Huffman codes.
function deflateCustom(data) {
  if (data.length === 0) return new Uint8Array(0);
  const lazy = tokenize(data);
  const blocks = splitBlocks(lazy.tlen);
  const cum = new Int32Array(lazy.tlen.length + 1);
  for (let i = 0; i < lazy.tlen.length; i++) cum[i + 1] = cum[i] + lazy.tlen[i];
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(data.length).fill(-1);
  const out = new BitWriter(data.length + 65536);
  for (let bi = 0; bi < blocks.length; bi++) {
    const [s, e] = blocks[bi];
    const bStart = cum[s];
    const bEnd = cum[e];
    const litFreq = new Int32Array(286);
    const distFreq = new Int32Array(30);
    for (let i = s; i < e; i++) {
      const sym = lazy.tsym[i];
      if (sym < 256) litFreq[sym]++;
      else {
        litFreq[sym]++;
        distFreq[DIST_SYM[lazy.tdist[i]]]++;
      }
    }
    litFreq[256]++;
    ensureTwoFreq(litFreq);
    if (distFreq.every((v) => v === 0)) distFreq[0] = 1;
    ensureTwoFreq(distFreq);
    const litLen = buildLengths(litFreq, 15);
    const distLen = buildLengths(distFreq, 15);
    const dp = optimalParse(data, bStart, bEnd, litLen, litLen, distLen, head, prev);
    encodeBlock(out, dp.tsym, dp.tdist, dp.tlen, 0, dp.tsym.length, bi === blocks.length - 1);
  }
  out.flush();
  return out.bytes();
}

// Wrap a raw DEFLATE stream as a zlib stream (header 0x78 0xDA + Adler-32).
function wrapZlib(rawDeflate, raw) {
  const out = new Uint8Array(rawDeflate.length + 6);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(rawDeflate, 2);
  new DataView(out.buffer).setUint32(out.length - 4, adler32(raw));
  return out;
}

// ---------------------------------------------------------------------------
// One image: screen the forms, deflate the winner, write the PNG
// ---------------------------------------------------------------------------

let dumpSeq = 0;

function encodeImage(inputBytes) {
  const { width, height, rgba } = decodePng(new Uint8Array(inputBytes));
  const best = screen(rgba, width, height);
  const raw = best.raw;
  const form = best.form;

  let idat = null;
  const dbg = process.env.PSQ_DEBUG ? (label, n) => console.error(`  ${label}: ${n}`) : null;
  const take = (label, candidate) => {
    if (dbg !== null) dbg(label, candidate === null ? -1 : candidate.length);
    if (candidate !== null && (idat === null || candidate.length < idat.length)) idat = candidate;
  };
  if (dbg !== null) dbg(`form ct=${form.colourType} raw`, raw.length);
  if (process.env.PSQ_DUMP_RAW) {
    try {
      writeFileSync(`/tmp/psq-raw-${dumpSeq++}.bin`, raw);
    } catch { /* dump is diagnostics only */ }
  }
  take('zlib9', deflateSync(raw, { level: 9 }));
  if (dbg !== null) dbg('zlib9-fixed', deflateSync(raw, { level: 9, strategy: constants.Z_FIXED }).length);
  take('zlib9-filtered', deflateSync(raw, { level: 9, strategy: constants.Z_FILTERED }));
  take('zlib9-mem9', deflateSync(raw, { level: 9, memLevel: 9 }));
  try {
    const custom = deflateCustom(raw);
    if (custom !== null) {
      const back = inflateRawSync(custom, { maxOutputLength: raw.length + 1 });
      if (back.length === raw.length && Buffer.from(back).equals(Buffer.from(raw))) {
        take('custom', wrapZlib(custom, raw));
      } else if (dbg !== null) dbg('custom ROUNDTRIP FAIL', custom.length);
    }
  } catch (e) {
    if (dbg !== null) {
      dbg(`custom ERROR ${String(e && e.message)}`, -1);
      console.error(e && e.stack ? String(e.stack).split('\n').slice(0, 6).join('\n') : '');
    }
  }

  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', new Uint8Array(idat)]);
  chunks.push(['IEND', new Uint8Array(0)]);
  const png = pngOf(chunks);

  // Self-check: the file must decode back to the exact same pixels.
  try {
    const check = decodePng(png);
    if (check.width !== width || check.height !== height) throw new Error('size');
    for (let i = 0; i < rgba.length; i++) {
      if (check.rgba[i] !== rgba[i]) throw new Error('pixel');
    }
    return Buffer.from(png);
  } catch {
    return Buffer.from(inputBytes);
  }
}

// ---------------------------------------------------------------------------
// Main: one run answers every instance of the set
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const input = readFileSync(join(I, id, 'image.png'));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), encodeImage(input));
}

// ---------------------------------------------------------------------------
// Optimal-parse DEFLATE: shortest-path (zopfli-style) tokenisation
// ---------------------------------------------------------------------------

// A Huffman alphabet needs at least two symbols with a code.
function ensureTwoFreq(freq) {
  let used = 0;
  let first = -1;
  for (let i = 0; i < freq.length; i++) {
    if (freq[i] > 0) {
      used++;
      if (first < 0) first = i;
    }
  }
  if (used === 1) {
    for (let i = 0; i < freq.length; i++) {
      if (i !== first) {
        freq[i] = 1;
        return;
      }
    }
  }
}

// The cheapest tokenisation of data[start, end) by shortest path: every
// position is a node, a literal edge costs its Huffman length, a match edge
// costs the length code plus extra bits plus the distance code plus extra
// bits. litCost/lenCost/distCost are the Huffman code lengths (in bits) of
// the cost model. head/prev are the hash chains over the whole stream; the
// caller keeps them current across blocks, and this function inserts each
// position it passes, so a match may only reference earlier bytes.
// Returns { tsym, tdist, tlen } in stream order.
function optimalParse(data, start, end, litCost, lenCost, distCost, head, prev) {
  // The longest length in each DEFLATE length-code tier: for one start and one
  // distance, only these lengths can be optimal, because lengths inside a tier
  // cost the same number of bits and a longer one reaches further.
  const TIER = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257, 258];
  const L = end - start;
  // Symbols the lazy parse never used have code length 0 in the cost model;
  // treating them as free makes the DP emit them everywhere. Give every
  // unused symbol a realistic long-code cost instead.
  const litCost2 = new Int16Array(286);
  for (let i = 0; i < 286; i++) litCost2[i] = litCost[i] === 0 ? 12 : litCost[i];
  const distCost2 = new Int16Array(30);
  for (let i = 0; i < 30; i++) distCost2[i] = distCost[i] === 0 ? 12 : distCost[i];
  const INF = 1 << 30;
  const cost = new Int32Array(L + 1);
  cost.fill(INF);
  const choiceLen = new Int16Array(L + 1);
  const choiceDist = new Int32Array(L + 1);
  cost[0] = 0;
  for (let j = 0; j < L; j++) {
    const c = cost[j];
    const pos = start + j;
    const litC = c + litCost2[data[pos]];
    if (litC < cost[j + 1]) {
      cost[j + 1] = litC;
      choiceLen[j + 1] = 1;
      choiceDist[j + 1] = 0;
    }
    const minPos = pos > WINDOW ? pos - WINDOW : 0;
    const m = findMatch(data, pos, end, minPos, head, prev, 128);
    const len = m[0];
    const dist = m[1];
    if (len >= 3) {
      const dc = distCost2[DIST_SYM[dist]] + DIST_EBITS[dist];
      for (let t = 0; t < TIER.length && TIER[t] <= len; t++) {
        const Lc = TIER[t];
        const mc = c + litCost2[LEN_SYM[Lc]] + LEN_EBITS[Lc] + dc;
        if (mc < cost[j + Lc]) {
          cost[j + Lc] = mc;
          choiceLen[j + Lc] = Lc;
          choiceDist[j + Lc] = dist;
        }
      }
    }
    if (pos + 3 <= end) insertPos(data, pos, head, prev);
  }
  let ntok = 0;
  let p = L;
  while (p > 0) {
    ntok++;
    p -= choiceLen[p];
  }
  const tsym = new Int32Array(ntok);
  const tdist = new Int32Array(ntok);
  const tlen = new Int32Array(ntok);
  p = L;
  let i = ntok;
  while (p > 0) {
    const l = choiceLen[p];
    const d = choiceDist[p];
    i--;
    if (l === 1) {
      tsym[i] = data[start + p - 1];
      tdist[i] = 0;
      tlen[i] = 1;
    } else {
      tsym[i] = LEN_SYM[l];
      tdist[i] = d;
      tlen[i] = l;
    }
    p -= l;
  }
  return { tsym, tdist, tlen };
}
