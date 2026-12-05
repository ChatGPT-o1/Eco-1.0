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
  return [1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3];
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
  let s = (Math.abs(Math.floor(seed)) % 2147483646) + 1;
  return () => (s = s * 16807 % 2147483647) / 2147483647;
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

function post(msg, transfer) { self.postMessage(msg, transfer || []); }

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'build') {
      const t0 = performance.now();
      const orders = build(m.bytes);
      post({ type: 'ready', orders, bytes: m.bytes.length, ms: Math.round(performance.now() - t0) });
    } else if (m.type === 'next') {
      const P = distribution(lastHist(m.prompt));
      const top = Array.from(P, (p, b) => [b, p]).sort((a, b) => b[1] - a[1]).slice(0, m.k || 10);
      const tail = m.prompt.subarray(Math.max(0, m.prompt.length - 20000));
      post({ type: 'next', id: m.id, top, bits: tail.length ? score(tail) : 0, n: tail.length });
    } else if (m.type === 'generate') {
      const t0 = performance.now();
      const gen = generate(m.prompt, m.n, m.temp, m.seed);
      post({ type: 'generate', id: m.id, gen, ms: Math.round(performance.now() - t0) }, [gen.buffer]);
    }
  } catch (err) {
    post({ type: 'error', text: String(err && err.message || err) });
  }
};
