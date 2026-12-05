// Byte-level n-gram model with interpolated modified Kneser-Ney smoothing: a port of ../ngram.py.
// Keys are numbers (an n-gram's bytes read as a base-256 integer), exact up to 6 bytes.
'use strict';
const N = 6;
let tab = [], ctxIdx = [], T = [], G = [], D = [];

function countRaw(bytes, k) {
  const m = new Map(), mod = 256 ** (k - 1);
  let key = 0;
  for (let i = 0; i < k - 1 && i < bytes.length; i++) key = key * 256 + bytes[i];
  for (let i = k - 1; i < bytes.length; i++) {
    key = (key % mod) * 256 + bytes[i];
    m.set(key, (m.get(key) || 0) + 1);
  }
  return m;
}

// Continuation counts for k-grams: how many distinct bytes precede each one among the (k+1)-grams.
function continuation(raw, k) {
  const m = new Map(), mod = 256 ** k;
  for (const key of raw.keys()) {
    const s = key % mod;
    m.set(s, (m.get(s) || 0) + 1);
  }
  return m;
}

function discounts(map) {
  let n1 = 0, n2 = 0, n3 = 0, n4 = 0;
  for (const c of map.values()) {
    if (c === 1) n1++; else if (c === 2) n2++; else if (c === 3) n3++; else if (c === 4) n4++;
  }
  if (!n1 || !n2 || !n3 || !n4) return [0.5, 1.0, 1.5];
  const y = n1 / (n1 + 2 * n2);
  const d = [1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3];
  return d.map((x, i) => Math.min(Math.max(x, 0.05), i + 0.95));  // keep each discount inside [0, c]
}

// Per context: total count of its continuations and gamma, the mass handed to the shorter context.
function contextStats(map, d) {
  const idx = new Map(), tot = [], mass = [];
  for (const [key, c] of map) {
    const h = Math.floor(key / 256);
    let i = idx.get(h);
    if (i === undefined) { i = tot.length; idx.set(h, i); tot.push(0); mass.push(0); }
    tot[i] += c;
    mass[i] += d[Math.min(c, 3) - 1];
  }
  const t = Float64Array.from(tot), g = new Float64Array(t.length);
  for (let i = 0; i < t.length; i++) g[i] = mass[i] / t[i];
  return [idx, t, g];
}

function build(bytes) {
  tab = new Array(N + 1);
  post({ type: 'progress', text: `Counting ${N}-byte sequences` });
  tab[N] = countRaw(bytes, N);
  for (let k = N - 1; k >= 1; k--) {
    post({ type: 'progress', text: `Counting ${k}-byte sequences` });
    const raw = k + 1 === N ? tab[N] : countRaw(bytes, k + 1);
    tab[k] = continuation(raw, k);
  }
  const orders = [];
  for (let k = 1; k <= N; k++) {
    D[k] = discounts(tab[k]);
    [ctxIdx[k], T[k], G[k]] = contextStats(tab[k], D[k]);
    orders.push({ k, ngrams: tab[k].size, contexts: T[k].length, d: D[k] });
  }
  return orders;
}

function histKey(hist, k) {
  let h = 0;
  for (let j = hist.length - (k - 1); j < hist.length; j++) h = h * 256 + hist[j];
  return h;
}

function prob(hist, w) {
  let p = 1 / 256;
  for (let k = 1; k <= N; k++) {
    const h = histKey(hist, k), i = ctxIdx[k].get(h);
    if (i === undefined) continue;
    const c = tab[k].get(h * 256 + w) || 0;
    p = (c ? c - D[k][Math.min(c, 3) - 1] : 0) / T[k][i] + G[k][i] * p;
  }
  return p;
}

function distribution(hist) {
  const P = new Float64Array(256).fill(1 / 256);
  for (let k = 1; k <= N; k++) {
    const h = histKey(hist, k), i = ctxIdx[k].get(h);
    if (i === undefined) continue;
    const t = T[k][i], g = G[k][i], m = tab[k], d = D[k], base = h * 256;
    for (let w = 0; w < 256; w++) {
      const c = m.get(base + w) || 0;
      P[w] = (c ? (c - d[Math.min(c, 3) - 1]) / t : 0) + g * P[w];
    }
  }
  return P;
}

function lastHist(bytes) {
  const h = new Array(N - 1).fill(0);
  for (const b of bytes.subarray(Math.max(0, bytes.length - (N - 1)))) { h.push(b); h.shift(); }
  return h;
}

function score(bytes) {
  const hist = new Array(N - 1).fill(0);
  let bits = 0;
  for (const b of bytes) { bits -= Math.log2(prob(hist, b)); hist.push(b); hist.shift(); }
  return bits;
}

function rng(seed) {
  let s = Math.imul(Math.floor(seed) | 0, 2654435761) >>> 0;  // mulberry32: well mixed from the first draw
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generate(prompt, n, temp, seed) {
  const hist = lastHist(prompt), out = [], rand = rng(seed), L = new Float64Array(256);
  for (let step = 0; step < n; step++) {
    const P = distribution(hist);
    let b = 0;
    if (temp <= 0) {
      for (let w = 1; w < 256; w++) if (P[w] > P[b]) b = w;
    } else {
      let top = -Infinity, sum = 0;
      for (let w = 0; w < 256; w++) { L[w] = Math.log(P[w]); if (L[w] > top) top = L[w]; }
      for (let w = 0; w < 256; w++) { L[w] = Math.exp((L[w] - top) / temp); sum += L[w]; }
      let r = rand() * sum;
      b = 255;
      for (let w = 0; w < 256; w++) { r -= L[w]; if (r <= 0) { b = w; break; } }
    }
    if (b === 0) break; // the model expects a new file here
    out.push(b); hist.push(b); hist.shift();
  }
  return new Uint8Array(out);
}


// ---------------------------------------------------------------- Coda 0
// Components (same order as coda0.py): orders 0..6 of the global model, file cache, long matches of 12 and 24
// bytes, and three code-aware models (column, word, state), mixed by a small trained gate (gate.json).
// Match and word tables are fixed-size hashed arrays, as in PAQ; column and state tables are exact.
const PAD = 24, CTXN = 8, CACHE_ORDER = 8, CACHE_D = 0.75, BITS = 22, MASK = (1 << BITS) - 1;
let gate = null, match = [], colTot, colCnt, stTot, stCnt, wordTot, wordCnt;

function fnv(arr, start, end, h = 2166136261) {
  for (let i = start; i < end; i++) { h ^= arr[i]; h = Math.imul(h, 16777619); }
  return h >>> 0;
}
const fnvByte = (h, b) => Math.imul(h ^ b, 16777619) >>> 0;
// Open-addressing table keyed by the full 32-bit hash (linear probing), so lookups do not share slots by accident.
class HTab {
  constructor(bits) { this.mask = (1 << bits) - 1; this.keys = new Uint32Array(1 << bits); this.used = new Uint8Array(1 << bits); this.vals = new Uint32Array(1 << bits); }
  slot(h) { let i = h & this.mask; while (this.used[i] && this.keys[i] !== h) i = (i + 1) & this.mask; return i; }
  inc(h) { const i = this.slot(h); this.used[i] = 1; this.keys[i] = h; this.vals[i]++; }
  get(h) { const i = this.slot(h); return this.used[i] ? this.vals[i] : 0; }
}
const incMap = (m, k) => m.set(k, (m.get(k) || 0) + 1);
const isIdent = (b) => (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b === 95;

class CodeState {
  constructor() {
    this.col = 0; this.indent = 0; this.quote = 0; this.depth = 0; this.inIndent = true; this.comment = false;
    this.prevLine = []; this.curLine = []; this.word = []; this.prevWord = [];
  }
  colKey(p1) {
    const above = this.col < this.prevLine.length ? this.prevLine[this.col] : 10;
    return ((above * 256 + p1) * 81 + Math.min(this.col, 80)) * 41 + Math.min(this.indent, 40);
  }
  wordHash(p1) {
    let h = fnvByte(2166136261, this.prevWord.length);
    h = fnv(this.prevWord, 0, this.prevWord.length, h);
    h = fnvByte(h, this.word.length);
    h = fnv(this.word, 0, this.word.length, h);
    return fnvByte(h, p1);
  }
  stateKey(hist) {
    const n = hist.length, q = this.quote === 34 ? 1 : this.quote === 39 ? 2 : 0;
    return ((q * 2 + (this.comment ? 1 : 0)) * 16 + this.depth) * 16777216 + hist[n - 3] * 65536 + hist[n - 2] * 256 + hist[n - 1];
  }
  feats() {
    return [Math.min(this.col, 80) / 80, Math.min(this.indent, 40) / 40, this.quote ? 1 : 0, this.comment ? 1 : 0, this.depth / 8];
  }
  prevIndent() { let i = 0; while (i < this.prevLine.length && (this.prevLine[i] === 32 || this.prevLine[i] === 9)) i++; return i; }
  update(b) {
    if (b === 10) {
      this.prevLine = this.curLine; this.curLine = [];
      this.col = 0; this.indent = 0; this.quote = 0; this.inIndent = true; this.comment = false;
    } else {
      this.curLine.push(b); this.col++;
      if (this.inIndent) { if (b === 32 || b === 9) this.indent++; else this.inIndent = false; }
      if (this.quote) { if (b === this.quote) this.quote = 0; }
      else if (!this.comment) {
        if (b === 34 || b === 39) this.quote = b;
        else if (b === 35) this.comment = true;
        else if (b === 40 || b === 91 || b === 123) this.depth = Math.min(this.depth + 1, 15);
        else if (b === 41 || b === 93 || b === 125) this.depth = Math.max(this.depth - 1, 0);
      }
    }
    if (isIdent(b)) { this.word.push(b); if (this.word.length > 24) this.word.shift(); }
    else if (this.word.length) { this.prevWord = this.word; this.word = []; }
  }
}

function buildCoda(bytes) {
  match = [];
  for (const L of gate.match_lens) {
    post({ type: 'progress', text: `Indexing ${L}-byte matches` });
    const tot = new HTab(BITS), cnt = new HTab(BITS + 1);
    for (let i = L; i < bytes.length; i++) {
      const h = fnv(bytes, i - L, i);
      tot.inc(h); cnt.inc(fnvByte(h, bytes[i]));
    }
    match.push([L, tot, cnt]);
  }
  post({ type: 'progress', text: 'Counting code structure' });
  colTot = new Map(); colCnt = new Map(); stTot = new Map(); stCnt = new Map();
  wordTot = new HTab(BITS); wordCnt = new HTab(BITS + 1);
  let st = new CodeState(), hist = [0, 0, 0];
  for (const y of bytes) {
    if (y === 0) { st = new CodeState(); hist = [0, 0, 0]; continue; }
    const p1 = hist[2], ck = st.colKey(p1), wh = st.wordHash(p1), sk = st.stateKey(hist);
    incMap(colTot, ck); incMap(colCnt, ck * 256 + y);
    wordTot.inc(wh); wordCnt.inc(fnvByte(wh, y));
    incMap(stTot, sk); incMap(stCnt, sk * 256 + y);
    st.update(y); hist.shift(); hist.push(y);
  }
}

function newState() {
  return { hist: new Array(PAD).fill(0), own: [], ownStr: '', grams: new Map(), ctxs: new Map(), st: new CodeState() };
}

function stepState(S, y) {
  const own = S.own;
  for (let k = 1; k <= CACHE_ORDER; k++) {  // file cache learns the byte
    if (own.length < k - 1) break;
    const h = S.ownStr.slice(S.ownStr.length - (k - 1)), g = h + String.fromCharCode(y);
    const isNew = !S.grams.has(g);
    S.grams.set(g, (S.grams.get(g) || 0) + 1);
    const e = S.ctxs.get(h) || [0, 0];
    S.ctxs.set(h, [e[0] + 1, e[1] + (isNew ? 1 : 0)]);
  }
  own.push(y); S.ownStr += String.fromCharCode(y);
  S.st.update(y); S.hist.push(y); S.hist.shift();
}

function normalize(Q) { let s = 0; for (let w = 0; w < 256; w++) s += Q[w]; for (let w = 0; w < 256; w++) Q[w] /= s; return Q; }

function codaDist(S) {
  const rows = [], fs = [];
  let P = new Float64Array(256).fill(1 / 256);
  rows.push(P);
  for (let k = 1; k <= N; k++) {  // global model, keeping every order
    const h = histKey(S.hist, k), i = ctxIdx[k].get(h);
    if (i === undefined) { fs.push(0, 0); rows.push(P); continue; }
    const t = T[k][i], g = G[k][i], m = tab[k], d = D[k], base = h * 256, Q = new Float64Array(256);
    for (let w = 0; w < 256; w++) { const c = m.get(base + w) || 0; Q[w] = (c ? (c - d[Math.min(c, 3) - 1]) / t : 0) + g * P[w]; }
    P = Q; rows.push(P); fs.push(Math.log1p(t) / 10, g);
  }
  const pg = P;

  let Pc = new Float64Array(256).fill(1 / 256);  // file cache
  const cconf = [];
  for (let k = 1; k <= CACHE_ORDER; k++) {
    if (S.own.length < k - 1) { cconf.push(0); continue; }
    const h = S.ownStr.slice(S.ownStr.length - (k - 1)), e = S.ctxs.get(h);
    if (!e) { cconf.push(0); continue; }
    const [t, u] = e, Q = new Float64Array(256);
    for (let w = 0; w < 256; w++) {
      const c = S.grams.get(h + String.fromCharCode(w)) || 0;
      Q[w] = (Math.max(c - CACHE_D, 0) + CACHE_D * u * Pc[w]) / t;
    }
    Pc = Q; cconf.push(Math.log1p(t) / 5);
  }
  rows.push(Pc);

  const mconf = [];
  for (const [L, tot, cnt] of match) {  // long matches
    const h = fnv(S.hist, S.hist.length - L, S.hist.length), t = tot.get(h), Q = new Float64Array(256);
    for (let w = 0; w < 256; w++) Q[w] = ((t ? cnt.get(fnvByte(h, w)) : 0) + 0.5 * pg[w]) / (t + 0.5);
    rows.push(normalize(Q)); mconf.push(Math.log1p(t) / 5);
  }

  const st = S.st, p1 = S.hist[S.hist.length - 1], kconf = [];
  {
    const k = st.colKey(p1), t = colTot.get(k) || 0, Q = new Float64Array(256);
    for (let w = 0; w < 256; w++) Q[w] = ((t ? colCnt.get(k * 256 + w) || 0 : 0) + pg[w]) / (t + 1);
    rows.push(normalize(Q)); kconf.push(Math.log1p(t) / 8);
  }
  {
    const h = st.wordHash(p1), t = wordTot.get(h), Q = new Float64Array(256);
    for (let w = 0; w < 256; w++) Q[w] = ((t ? wordCnt.get(fnvByte(h, w)) : 0) + pg[w]) / (t + 1);
    rows.push(normalize(Q)); kconf.push(Math.log1p(t) / 8);
  }
  {
    const k = st.stateKey(S.hist), t = stTot.get(k) || 0, Q = new Float64Array(256);
    for (let w = 0; w < 256; w++) Q[w] = ((t ? stCnt.get(k * 256 + w) || 0 : 0) + pg[w]) / (t + 1);
    rows.push(normalize(Q)); kconf.push(Math.log1p(t) / 8);
  }

  const feats = fs.concat(cconf, mconf, kconf, st.feats(), [Math.log1p(S.own.length) / 8]);
  const w = gateWeights(S.hist.slice(S.hist.length - CTXN), feats), out = new Float64Array(256);
  for (let j = 0; j < rows.length; j++) { const r = rows[j], wj = w[j]; for (let b = 0; b < 256; b++) out[b] += wj * r[b]; }
  return { P: out, w };
}

function gateWeights(ctx, feats) {
  const x = [];
  for (const b of ctx) for (const v of gate.emb[b]) x.push(v);
  for (const v of feats) x.push(v);
  const h = gate.hid_b.map((b, i) => { let s = b; const row = gate.hid_w[i]; for (let j = 0; j < x.length; j++) s += row[j] * x[j]; return Math.tanh(s); });
  const z = gate.out_b.map((b, c) => { let s = b; const row = gate.out_w[c]; for (let i = 0; i < h.length; i++) s += row[i] * h[i]; return s; });
  const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

// Generation-only repetition guard: damp a byte that would extend a run of one character, a third space inside a
// line, indentation deeper than 4 past the line above, or a passage that already appeared in this text.
function guard(P, S) {
  const own = S.own, n = own.length, st = S.st;
  if (n >= 4 && own[n - 1] === own[n - 2] && own[n - 2] === own[n - 3] && own[n - 3] === own[n - 4] && !(own[n - 1] === 32 && st.inIndent)) P[own[n - 1]] *= 0.1;
  if (!st.inIndent && n >= 2 && own[n - 1] === 32 && own[n - 2] === 32) P[32] *= 0.15;
  if (st.inIndent && st.indent >= st.prevIndent() + 4) P[32] *= 0.1;
  if (n >= 32) {
    const i = S.ownStr.lastIndexOf(S.ownStr.slice(n - 16), n - 17);
    if (i >= 0) P[own[i + 16]] *= 0.3;
  }
  return normalize(P);
}

function codaScore(bytes) {
  const S = newState();
  let bits = 0;
  for (const y of bytes) { bits -= Math.log2(codaDist(S).P[y]); stepState(S, y); }
  return { S, bits };
}

function codaGenerate(prompt, n, temp, seed, useGuard, stop = -1) {
  const S = newState(), rand = rng(seed), out = [], L = new Float64Array(256);
  for (const y of prompt) stepState(S, y);
  for (let step = 0; step < n; step++) {
    let P = codaDist(S).P;
    if (useGuard) P = guard(P, S);
    let b = 0;
    if (temp <= 0) { for (let w = 1; w < 256; w++) if (P[w] > P[b]) b = w; }
    else {
      let top = -Infinity, sum = 0;
      for (let w = 0; w < 256; w++) { L[w] = Math.log(P[w]); if (L[w] > top) top = L[w]; }
      for (let w = 0; w < 256; w++) { L[w] = Math.exp((L[w] - top) / temp); sum += L[w]; }
      let r = rand() * sum; b = 255;
      for (let w = 0; w < 256; w++) { r -= L[w]; if (r <= 0) { b = w; break; } }
    }
    if (b === 0 || b === stop) break;
    out.push(b); stepState(S, b);
  }
  return new Uint8Array(out);
}

function post(msg, transfer) { self.postMessage(msg, transfer || []); }

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'build') {
      const t0 = performance.now();
      gate = m.gate;
      const orders = build(m.bytes);
      buildCoda(m.bytes);
      post({ type: 'ready', orders, bytes: m.bytes.length, ms: Math.round(performance.now() - t0) });
    } else if (m.type === 'check') {
      const bytes = new TextEncoder().encode(m.text);
      post({ type: 'check', bits: codaScore(bytes).bits, n: bytes.length });
    } else if (m.type === 'next') {
      let P, bits, n, weights = null;
      if (m.mode === 'coda') {
        const tail = m.prompt.subarray(Math.max(0, m.prompt.length - 3000));
        const r = codaScore(tail), d = codaDist(r.S);
        P = d.P; bits = r.bits; n = tail.length; weights = d.w;
      } else {
        const tail = m.prompt.subarray(Math.max(0, m.prompt.length - 20000));
        P = distribution(lastHist(m.prompt)); bits = tail.length ? score(tail) : 0; n = tail.length;
      }
      const top = Array.from(P, (p, b) => [b, p]).sort((a, b) => b[1] - a[1]).slice(0, m.k || 10);
      post({ type: 'next', id: m.id, top, bits, n, weights });
    } else if (m.type === 'generate') {
      const t0 = performance.now();
      const gen = m.mode === 'coda' ? codaGenerate(m.prompt, m.n, m.temp, m.seed, m.guard, m.stop) : generate(m.prompt, m.n, m.temp, m.seed);
      post({ type: 'generate', id: m.id, gen, ms: Math.round(performance.now() - t0) }, [gen.buffer]);
    }
  } catch (err) {
    post({ type: 'error', text: String(err && err.message || err) });
  }
};
