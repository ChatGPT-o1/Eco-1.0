// Train Coda 0 Chat's 1K-parameter reranker (18 features -> 51 tanh -> 1 score) and write chat/rerank.json.
//
// Data: dialogues the n-gram never counted (tokens.json "test"). For every Coda turn the group is the real reply,
// 6 replies sampled from the n-gram with retrieval hints, and 3 real replies taken from other dialogues (fluent but off-topic).
// The loss is softmax cross-entropy over the group with the real reply as the target, so the reranker learns
// both "sounds like a person" and "answers this message". The first 80% of dialogues train, the rest evaluate.
//
//   node chat/train_rerank.js
const fs = require('fs'), path = require('path');
const HERE = __dirname;
global.self = { postMessage: () => {} };
global.performance = require('perf_hooks').performance;
eval(fs.readFileSync(path.join(HERE, 'tworker.js'), 'utf8')
  + ';global.W = { build, buildIdf, encode, Cache, sampleReply, scoreReply, convoContext, features, rng, buildIndex, retrieve, grammarBits, buildClasses, init: (t) => { vocab = t.vocab; V = vocab.length; split = new RegExp(t.split, "g"); t.merges.forEach(([a, b], i) => rank.set(a + "\\u0000" + b, i)); vocab.forEach((s, i) => tid.set(s, i)); } }');

const tok = JSON.parse(fs.readFileSync(path.join(HERE, 'tokens.json')));
const raw = fs.readFileSync(path.join(HERE, 'tokens.bin'));
const ids = new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
W.init(tok); W.build(ids); W.buildIdf(ids); W.buildIndex(ids); W.buildClasses(ids, tok.classes);
const log = (s) => console.log(`[${(performance.now() / 1000).toFixed(0)}s] ${s}`);
log('n-gram built');

const dialogues = tok.test.ids.map((d) => d.slice(1).map((i) => tok.vocab[i]).join('').split('\n').filter((l) => l.trim()));
const allReplies = dialogues.flatMap((d) => d.filter((l) => l.startsWith('Coda:')).map((l) => l.slice(5)));
const pick = W.rng(7);
const opts = { temp: 0.7, topP: 0.9, penalty: 0.7, max: 40 };
const groups = [];
dialogues.forEach((lines, di) => {
  for (let t = 1; t < lines.length; t++) {
    if (!lines[t].startsWith('Coda:')) continue;
    const text = lines.slice(Math.max(0, t - 8), t).join('\n') + '\nCoda:';
    const hist = [0], cache = new W.Cache();
    for (const y of W.encode(text)) { cache.add(hist, y); hist.push(y); }
    const ctx = W.convoContext(text), hint = W.retrieve(ctx.msg); ctx.hint = hint;
    const make = (r) => { r.text = r.ids.map((i) => tok.vocab[i]).join('').trim(); r.gram = W.grammarBits(hist, r.ids); return W.features(r, ctx); };
    const g = [make(W.scoreReply(hist, cache, W.encode(lines[t].slice(5))))];  // index 0: the real reply
    for (let s = 0; s < 6; s++) g.push(make(W.sampleReply(hist, cache, W.rng(di * 100 + t * 10 + s), opts, hint)));
    for (let s = 0; s < 3; s++) g.push(make(W.scoreReply(hist, cache, W.encode(allReplies[Math.floor(pick() * allReplies.length)]))));
    groups.push({ di, g });
  }
  if (di % 50 === 0) log(`dialogue ${di}/${dialogues.length}, ${groups.length} groups`);
});
const cut = Math.floor(dialogues.length * 0.8), train = groups.filter((x) => x.di < cut), test = groups.filter((x) => x.di >= cut);

// The reranker: 16 -> 56 tanh -> 1, trained with Adam.
const F = 18, H = 51, rand = W.rng(1);
const p = { w1: Array.from({ length: H }, () => Array.from({ length: F }, () => (rand() - 0.5) * 0.5)), b1: new Array(H).fill(0),
  w2: Array.from({ length: H }, () => (rand() - 0.5) * 0.5), b2: 0 };
const nParams = H * F + H + H + 1;
const flat = () => [...p.w1.flat(), ...p.b1, ...p.w2, p.b2];
const unflat = (v) => { let k = 0; for (const r of p.w1) for (let j = 0; j < F; j++) r[j] = v[k++]; for (let i = 0; i < H; i++) p.b1[i] = v[k++]; for (let i = 0; i < H; i++) p.w2[i] = v[k++]; p.b2 = v[k++]; };
function forward(f) { const h = p.w1.map((r, i) => Math.tanh(r.reduce((s, w, j) => s + w * f[j], p.b1[i]))); return { h, s: h.reduce((s, x, i) => s + x * p.w2[i], p.b2) }; }
function groupGrad(g, grad) {
  const outs = g.map(forward), mx = Math.max(...outs.map((o) => o.s)), e = outs.map((o) => Math.exp(o.s - mx)), Z = e.reduce((a, b) => a + b, 0);
  outs.forEach((o, c) => {
    const d = e[c] / Z - (c === 0 ? 1 : 0);  // dLoss/dscore
    let k = 0;
    const dh = o.h.map((h, i) => d * p.w2[i] * (1 - h * h));
    for (let i = 0; i < H; i++) for (let j = 0; j < F; j++) grad[k++] += dh[i] * g[c][j];
    for (let i = 0; i < H; i++) grad[k++] += dh[i];
    for (let i = 0; i < H; i++) grad[k++] += d * o.h[i];
    grad[k++] += d;
  });
  return -Math.log(e[0] / Z);
}
function evaluate(set) {
  let top = 0, beatsSamples = 0, beatsRandom = 0;
  for (const { g } of set) {
    const s = g.map((f) => forward(f).s);
    if (s.every((x, i) => i === 0 || s[0] > x)) top++;
    if (s.slice(1, 7).every((x) => s[0] > x)) beatsSamples++;
    if (s.slice(7).every((x) => s[0] > x)) beatsRandom++;
  }
  return `real reply ranked first of 10: ${(100 * top / set.length).toFixed(1)}% (chance 10%); above all 6 n-gram samples ${(100 * beatsSamples / set.length).toFixed(1)}%; above all 3 off-topic replies ${(100 * beatsRandom / set.length).toFixed(1)}% (chance 25%)`;
}

let v = flat(); const m1 = new Array(nParams).fill(0), m2 = new Array(nParams).fill(0); let step = 0;
for (let epoch = 0; epoch < 30; epoch++) {
  const order = train.map((_, i) => i).sort(() => rand() - 0.5);
  let loss = 0;
  for (let b = 0; b < order.length; b += 32) {
    const grad = new Array(nParams).fill(0), batch = order.slice(b, b + 32);
    for (const i of batch) loss += groupGrad(train[i].g, grad);
    step++;
    for (let k = 0; k < nParams; k++) {
      const gk = grad[k] / batch.length;
      m1[k] = 0.9 * m1[k] + 0.1 * gk; m2[k] = 0.999 * m2[k] + 0.001 * gk * gk;
      v[k] -= 0.01 * (m1[k] / (1 - 0.9 ** step)) / (Math.sqrt(m2[k] / (1 - 0.999 ** step)) + 1e-8);
    }
    unflat(v);
  }
  if (epoch % 10 === 9) log(`epoch ${epoch + 1}: train loss ${(loss / train.length).toFixed(3)}`);
}
log(`${nParams} parameters; ${train.length} training groups, ${test.length} held-out groups`);
log('held-out: ' + evaluate(test));
const r = (x) => Math.round(x * 1e5) / 1e5;
fs.writeFileSync(path.join(HERE, 'rerank.json'), JSON.stringify({ params: nParams, w1: p.w1.map((row) => row.map(r)), b1: p.b1.map(r), w2: p.w2.map(r), b2: r(p.b2),
  eval: evaluate(test) }));
log('wrote rerank.json');
