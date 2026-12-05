'use strict';
// Coda 0, token level: next-token prediction over a 4096-token BPE vocabulary, like an LLM's output layer, but the
// probabilities come from counting. A 4-gram interpolated Kneser-Ney model over tokens is adapted to the current
// conversation by a token cache (absolute discounting over what has been said so far), then sampled with
// temperature, top-p and a repetition penalty, one token at a time.

const N = 4;
let V = 0, vocab = [], rank = new Map(), tid = new Map(), split = null;
let ctx = [];      // ctx[k]: Map context key -> {t, g, ws: Int32Array, cs: Float64Array}
let D = [];
const CACHE_ORDER = 3, CACHE_D = 0.8;

const post = (m) => self.postMessage(m);

function discounts(counts) {
  let n1 = 0, n2 = 0, n3 = 0, n4 = 0;
  for (const c of counts.values()) { if (c === 1) n1++; else if (c === 2) n2++; else if (c === 3) n3++; else if (c === 4) n4++; }
  if (!n1 || !n2 || !n3 || !n4) return [0.5, 1.0, 1.5];
  const y = n1 / (n1 + 2 * n2);
  return [1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3].map((x, i) => Math.min(Math.max(x, 0.05), i + 0.95));
}

function build(ids) {
  const raw = [null];
  for (let k = 1; k <= N; k++) {  // raw counts of every k-gram that does not cross a dialogue start
    post({ type: 'progress', text: `Counting ${k}-token sequences` });
    const m = new Map();
    outer: for (let i = k - 1; i < ids.length; i++) {
      let key = 0;
      for (let j = i - k + 1; j <= i; j++) { if (ids[j] === 0 && j > i - k + 1) continue outer; key = key * V + ids[j]; }
      m.set(key, (m.get(key) || 0) + 1);
    }
    raw.push(m);
  }
  const stats = [];
  for (let k = 1; k <= N; k++) {
    let table = raw[k];
    if (k < N) {  // lower orders use continuation counts: how many distinct tokens precede the k-gram
      table = new Map();
      const mod = V ** k;
      for (const key of raw[k + 1].keys()) { const s = key % mod; table.set(s, (table.get(s) || 0) + 1); }
    }
    const d = discounts(table);
    D[k] = d;
    const groups = new Map();
    for (const [key, c] of table) {
      const h = Math.floor(key / V), w = key - h * V;
      let e = groups.get(h);
      if (!e) groups.set(h, e = { t: 0, n: [0, 0, 0], list: [] });
      e.t += c; e.n[Math.min(c, 3) - 1]++; e.list.push(w, c);
    }
    const m = new Map();
    for (const [h, e] of groups) {
      const n = e.list.length / 2, ws = new Int32Array(n), cs = new Float64Array(n);
      for (let i = 0; i < n; i++) { ws[i] = e.list[2 * i]; const c = e.list[2 * i + 1]; cs[i] = (c - d[Math.min(c, 3) - 1]) / e.t; }
      m.set(h, { t: e.t, g: (d[0] * e.n[0] + d[1] * e.n[1] + d[2] * e.n[2]) / e.t, ws, cs });
    }
    ctx[k] = m;
    stats.push({ k, ngrams: table.size, contexts: m.size, d });
  }
  return stats;
}

// P(next token | last N-1 tokens) from the counted model, as a full distribution over the vocabulary.
function knDist(hist) {
  let P = new Float64Array(V).fill(1 / V);
  for (let k = 1; k <= N; k++) {
    if (hist.length < k - 1) break;
    let h = 0;
    for (let j = hist.length - (k - 1); j < hist.length; j++) h = h * V + hist[j];
    const e = ctx[k].get(h);
    if (!e) continue;
    const Q = new Float64Array(V);
    for (let w = 0; w < V; w++) Q[w] = e.g * P[w];
    for (let i = 0; i < e.ws.length; i++) Q[e.ws[i]] += e.cs[i];
    P = Q;
  }
  return P;
}

// The conversation cache: absolute-discounting model over this conversation's own tokens, backing off to the counted model.
class Cache {
  constructor() { this.grams = new Map(); this.ctxs = new Map(); }
  add(hist, y) {
    for (let k = 1; k <= CACHE_ORDER; k++) {
      if (hist.length < k - 1) break;
      const h = hist.slice(hist.length - (k - 1)).join(','), g = h + '|' + y;
      const isNew = !this.grams.has(g);
      this.grams.set(g, (this.grams.get(g) || 0) + 1);
      const e = this.ctxs.get(h) || { t: 0, u: 0, ws: [] };
      e.t++; if (isNew) { e.u++; e.ws.push(y); }
      this.ctxs.set(h, e);
    }
  }
  dist(hist, base) {
    let P = base;
    for (let k = 1; k <= CACHE_ORDER; k++) {
      if (hist.length < k - 1) break;
      const h = hist.slice(hist.length - (k - 1)).join(','), e = this.ctxs.get(h);
      if (!e) continue;
      const Q = new Float64Array(V), lam = CACHE_D * e.u / e.t;
      for (let w = 0; w < V; w++) Q[w] = lam * P[w];
      for (const w of e.ws) Q[w] += Math.max(this.grams.get(h + '|' + w) - CACHE_D, 0) / e.t;
      P = Q;
    }
    return P;
  }
}

let LAMBDA = 0.06;  // share of the conversation cache in the blend
function blend(base, C) { const P = new Float64Array(V); for (let w = 0; w < V; w++) P[w] = (1 - LAMBDA) * base[w] + LAMBDA * C[w]; return P; }
function predict(hist, cache) { const base = knDist(hist); return blend(base, cache.dist(hist, base)); }

// --- tokenizer (same BPE as chat/train_tokens.py)
const FIX = { '’': "'", '‘': "'", '“': '"', '”': '"', '–': '-', '—': '-', '…': '...' };
const wordCache = new Map();
function bpe(w) {
  if (wordCache.has(w)) return wordCache.get(w);
  const parts = [...w];
  while (parts.length > 1) {
    let best = -1, br = Infinity;
    for (let i = 0; i < parts.length - 1; i++) { const r = rank.get(parts[i] + '\u0000' + parts[i + 1]); if (r !== undefined && r < br) { br = r; best = i; } }
    if (best < 0) break;
    parts.splice(best, 2, parts[best] + parts[best + 1]);
  }
  wordCache.set(w, parts);
  return parts;
}
function encode(text) {
  text = [...text].map((c) => FIX[c] || c).join('').normalize('NFKD').replace(/[^\n -~]/g, '');
  const out = [];
  for (const w of text.match(split) || []) for (const p of bpe(w)) { const i = tid.get(p); if (i !== undefined) out.push(i); }
  return out;
}

function rng(seed) {
  let s = Math.imul(Math.floor(seed) | 0, 2654435761) >>> 0;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// ---------------------------------------------------------------- sampling and the reranker
function sampleReply(hist0, cache, rand, m, hint = null) {
  const hist = hist0.slice(), nl = tid.get('\n'), used = new Map(), ids = [], ps = [], nudged = [];
  for (let step = 0; step < (m.max || 60); step++) {
    const P0 = predict(hist, cache);
    let P = P0;
    if (hint) {  // retrieval hint: a weak boost to topic tokens, and a hard block on copying 5 tokens in a row
      P = new Float64Array(V); let z = 0;
      for (let w = 0; w < V; w++) { P[w] = P0[w] * (1 + HINT_BETA * hint.boost[w]); z += P[w]; }
      for (let w = 0; w < V; w++) P[w] /= z;
      const nexts = hint.block.get(hist.slice(-4).join(','));
      if (nexts) for (const w of nexts) P[w] = 0;
    }
    P[0] = 0;
    if (step === 0) P[nl] = 0;
    const L = new Float64Array(V);  // LLM-style decoding: repetition penalty, temperature, nucleus (top-p)
    for (let w = 0; w < V; w++) L[w] = P[w] > 0 ? Math.log(P[w]) - (used.get(w) || 0) * m.penalty : -Infinity;
    let y;
    if (m.temp <= 0) { y = 0; for (let w = 1; w < V; w++) if (L[w] > L[y]) y = w; }
    else {
      let mx = -Infinity; for (let w = 0; w < V; w++) if (L[w] > mx) mx = L[w];
      const order = [], q = new Float64Array(V); let sum = 0;
      for (let w = 0; w < V; w++) { q[w] = Math.exp((L[w] - mx) / m.temp); sum += q[w]; }
      for (let w = 0; w < V; w++) if (q[w] / sum > 1e-5) order.push(w);
      order.sort((a, b) => q[b] - q[a]);
      let acc = 0; const keep = [];
      for (const w of order) { keep.push(w); acc += q[w] / sum; if (acc >= m.topP) break; }
      let tot = 0; for (const w of keep) tot += q[w];
      let r = rand() * tot; y = keep[keep.length - 1];
      for (const w of keep) { r -= q[w]; if (r <= 0) { y = w; break; } }
    }
    if (y === nl) break;
    ids.push(y); ps.push(P0[y]); nudged.push(hint ? P[y] > P0[y] * 1.25 : false); hist.push(y); used.set(y, (used.get(y) || 0) + 1);
  }
  return { ids, ps, nudged };
}

// Score a given reply (token ids) under the n-gram, for training the reranker on real and random replies.
function scoreReply(hist0, cache, ids) {
  const hist = hist0.slice(), ps = [];
  for (const y of ids) { ps.push(predict(hist, cache)[y]); hist.push(y); }
  return { ids, ps };
}

let idf = new Map(), idfDefault = 8, rr = null;
const words = (t) => (t.toLowerCase().match(/[a-z0-9']+/g) || []);
function buildIdf(ids) {
  const df = new Map(), nl = tid.get('\n');
  let line = '', n = 0;
  const flush = () => { if (line) { n++; for (const w of new Set(words(line))) df.set(w, (df.get(w) || 0) + 1); } line = ''; };
  for (const t of ids) { if (t === nl || t === 0) flush(); else line += vocab[t]; }
  flush();
  for (const [w, c] of df) idf.set(w, Math.log(n / c));
  idfDefault = Math.log(n);
}
const wIdf = (w) => idf.get(w) ?? idfDefault;

function convoContext(text) {
  const lines = text.split('\n').filter((l) => l.trim());
  const you = lines.filter((l) => l.startsWith('You:')), coda = lines.filter((l) => l.startsWith('Coda:') && l.length > 5);
  const msg = (you[you.length - 1] || '').slice(4).trim();
  return { msg, msgW: words(msg), recentW: new Set(words(lines.slice(-7, -1).join(' '))),
    prevReplies: new Set(coda.map((l) => l.slice(5).trim().toLowerCase())) };
}

// 17 answer-free features of (conversation, candidate reply). The reranker only sees these.
function features(c, ctx) {
  const n = Math.max(c.ps.length, 1), lp = c.ps.map((p) => Math.log2(p));
  const mean = lp.reduce((a, b) => a + b, 0) / n, min = lp.length ? Math.min(...lp) : -20;
  const cw = words(c.text), cs = new Set(cw), ms = new Set(ctx.msgW);
  let shared = 0, cTot = 0, mTot = 0;
  for (const w of cs) { cTot += wIdf(w); if (ms.has(w)) shared += wIdf(w); }
  for (const w of ms) mTot += wIdf(w);
  let recent = 0; for (const w of cs) if (ctx.recentW.has(w) && !ms.has(w)) recent += wIdf(w);
  const union = new Set([...cs, ...ms]).size || 1;
  const tri = (a) => { const r = new Set(); for (let i = 0; i + 2 < a.length; i++) r.add(a.slice(i, i + 3).join(' ')); return r; };
  const mt = tri(ctx.msgW), ct = tri(cw); let par = 0; for (const t of ct) if (mt.has(t)) par++;
  const t = c.text, q = /\?\s*$/.test(ctx.msg) ? 1 : 0, ans = /^(yes|no|yeah|sure|ok|okay|of course|i|well|sorry|not)\b/i.test(t) ? 1 : 0;
  return [mean / 10, min / 20, Math.log1p(n) / 4, shared / (cTot + mTot + 1) * 2, (cs.size ? [...cs].filter((w) => ms.has(w)).length / union : 0),
    recent / (cTot + 1), ct.size ? par / ct.size : 0, q, ans, q * ans, /[.!?]["']?$/.test(t) ? 1 : 0, t.includes('?') ? 1 : 0,
    cw.length ? 1 - cs.size / cw.length : 0, lp.filter((x) => x < -10).length / n, Math.log1p(ctx.msgW.length) / 4,
    ctx.prevReplies.has(t.toLowerCase()) ? 1 : 0, hintOverlap(cs, ctx.hint)];
}

function hintOverlap(cs, hint) {  // how much of the reply is on the retrieved topic (0 without hints)
  if (!hint) return 0;
  let s = 0; for (const w of cs) s += hint.weights.get(w) || 0;
  return Math.min(s, 3) / 3;
}

function rrScore(f) {
  let s = rr.b2;
  for (let i = 0; i < rr.w1.length; i++) {
    let h = rr.b1[i]; const row = rr.w1[i];
    for (let j = 0; j < f.length; j++) h += row[j] * f[j];
    s += rr.w2[i] * Math.tanh(h);
  }
  return s;
}

// ---------------------------------------------------------------- retrieval (hints only, never quoted)
// Every line in the counted dialogues is indexed with the reply that followed it. For a new message, the most similar
// lines (TF-IDF cosine) are found; their replies only supply topic words that get a small probability boost.
const HINT_BETA = 3, HINT_K = 8;
let pairs = [], postings = new Map();
function buildIndex(ids) {
  post({ type: 'progress', text: 'Indexing past conversations' });
  const nl = tid.get('\n');
  let dialog = [], line = [];
  const endDialog = () => {
    for (let i = 0; i + 1 < dialog.length; i++) {
      const ws = words(dialog[i].map((t) => vocab[t]).join('').replace(/^(You|Coda):/, ''));
      if (!ws.length) continue;
      const tf = new Map(); for (const w of ws) tf.set(w, (tf.get(w) || 0) + 1);
      let norm = 0; for (const [w, c] of tf) norm += (c * wIdf(w)) ** 2;
      const reply = dialog[i + 1].slice(2);  // drop the "You"/"Coda" and ":" tokens
      const id = pairs.length;
      pairs.push({ norm: Math.sqrt(norm), reply: Uint16Array.from(reply) });
      for (const [w, c] of tf) { let p = postings.get(w); if (!p) postings.set(w, p = []); p.push(id, c); }
    }
    dialog = [];
  };
  for (const t of ids) {
    if (t === 0) { if (line.length) dialog.push(line); line = []; endDialog(); }
    else if (t === nl) { if (line.length) dialog.push(line); line = []; }
    else line.push(t);
  }
  if (line.length) dialog.push(line);
  endDialog();
}

function retrieve(msg) {
  const ws = words(msg), tf = new Map();
  for (const w of ws) tf.set(w, (tf.get(w) || 0) + 1);
  let qn = 0; for (const [w, c] of tf) qn += (c * wIdf(w)) ** 2;
  qn = Math.sqrt(qn) || 1;
  const score = new Map();
  for (const [w, c] of tf) {
    const p = postings.get(w); if (!p || p.length > 60000) continue;  // skip the very commonest words
    const q = c * wIdf(w) ** 2;
    for (let i = 0; i < p.length; i += 2) score.set(p[i], (score.get(p[i]) || 0) + q * p[i + 1]);
  }
  const top = [...score].map(([id, s]) => [id, s / (qn * pairs[id].norm)]).sort((a, b) => b[1] - a[1]).slice(0, HINT_K);
  const boost = new Float64Array(V), block = new Map(), shown = [];
  for (const [id, sim] of top) {
    const r = pairs[id].reply;
    shown.push([[...r].map((t) => vocab[t]).join('').trim(), sim]);
    for (const t of r) {  // topic tokens: content words (rare enough), weighted by how similar the matched line was
      const w = vocab[t].trim().toLowerCase();
      if (vocab[t][0] === ' ' && /^[a-z]{3,}$/.test(w) && wIdf(w) > 4) boost[t] = Math.max(boost[t], sim);
    }
    for (let i = 0; i + 4 < r.length; i++) {  // every 5-token run of a retrieved reply is blocked
      const k = Array.from(r.slice(i, i + 4)).join(','); let b = block.get(k); if (!b) block.set(k, b = []); b.push(r[i + 4]);
    }
  }
  let mx = 0; for (let w = 0; w < V; w++) mx = Math.max(mx, boost[w]);
  if (mx > 0) for (let w = 0; w < V; w++) boost[w] /= mx;
  const hintWords = [...new Set(Array.from(boost, (b, w) => [w, b]).filter(([, b]) => b > 0).sort((a, b) => b[1] - a[1]).map(([w]) => vocab[w].trim()))].slice(0, 12);
  const weights = new Map(); for (let t = 0; t < V; t++) if (boost[t] > 0) weights.set(vocab[t].trim().toLowerCase(), boost[t]);
  return { boost, block, shown, hintWords, weights };
}

const top = (P, k) => Array.from(P, (p, w) => [w, p]).sort((a, b) => b[1] - a[1]).slice(0, k).map(([w, p]) => [vocab[w], p]);

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'build') {
      const t0 = performance.now();
      vocab = m.tok.vocab; V = vocab.length; split = new RegExp(m.tok.split, 'g');
      m.tok.merges.forEach(([a, b], i) => rank.set(a + '\u0000' + b, i));
      vocab.forEach((t, i) => tid.set(t, i));
      const idsArr = new Uint16Array(m.ids), stats = build(idsArr);
      buildIdf(idsArr);
      buildIndex(idsArr);
      post({ type: 'ready', stats, tokens: m.ids.byteLength / 2, V, ms: Math.round(performance.now() - t0) });
    } else if (m.type === 'lambda') { LAMBDA = m.v;
    } else if (m.type === 'eval') {  // bits per byte on unseen dialogues, with and without the cache
      let kn = 0, mix = 0;
      for (const doc of m.docs) {
        const cache = new Cache();
        for (let i = 1; i < doc.length; i++) {
          const hist = doc.slice(0, i), base = knDist(hist), P = blend(base, cache.dist(hist, base));
          kn -= Math.log2(base[doc[i]]); mix -= Math.log2(P[doc[i]]); cache.add(hist, doc[i]);
        }
      }
      post({ type: 'eval', kn: kn / m.bytes, coda: mix / m.bytes });
    } else if (m.type === 'rerank') {
      rr = m.weights;
    } else if (m.type === 'reply') {
      // m.text is the whole conversation so far, ending with "Coda:". Sample K candidate replies from the n-gram,
      // let the 1K-parameter reranker pick one, then stream the winner's tokens.
      const t0 = performance.now(), hist = [0], cache = new Cache();
      for (const y of encode(m.text)) { cache.add(hist, y); hist.push(y); }
      const first = top(predict(hist, cache), 8), K = m.k || 1, cands = [], seen = new Set();
      const ctx0 = convoContext(m.text), hint = m.hints ? retrieve(ctx0.msg) : null;
      for (let c = 0; c < K; c++) {
        const r = sampleReply(hist, cache, rng(m.seed * 1000 + c), m, hint);
        const key = r.ids.join(',');
        if (seen.has(key)) continue;
        seen.add(key); cands.push(r);
      }
      const ctx = ctx0; ctx.hint = hint;
      for (const c of cands) { c.text = c.ids.map((t) => vocab[t]).join('').trim(); c.score = rr && K > 1 ? rrScore(features(c, ctx)) : 0; }
      const order = cands.map((c, i) => i).sort((a, b) => cands[b].score - cands[a].score), best = cands[order[0]];
      for (let i = 0; i < best.ids.length; i++) post({ type: 'token', id: m.id, text: vocab[best.ids[i]], p: best.ps[i], nudged: best.nudged[i] });
      post({ type: 'done', id: m.id, ms: Math.round(performance.now() - t0), first, context: hist.length,
        alts: order.map((i) => [cands[i].text, cands[i].score]), hint: hint && { words: hint.hintWords, matches: hint.shown.slice(0, 3) } });
    }
  } catch (err) {
    post({ type: 'error', text: String(err && err.stack || err) });
  }
};
