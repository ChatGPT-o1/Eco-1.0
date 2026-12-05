// Fixed test for Coda 0 Chat: 100 messages from held-out dialogues (never counted, never used to train the reranker),
// one reply per setting, scored three ways:
//   topic    idf-weighted word overlap (F1) between Coda's reply and the reply the real person gave (higher is better)
//   fluency  bits per token of the reply under a BACKWARD token model (right to left), which generation never uses,
//            so it is an independent judge of whether the sentence holds together (lower is better)
//   generic  share of replies of 2 words or fewer ("OK.", "Not bad.") (lower is better)
//   node chat/eval_chat.js
const fs = require('fs'), path = require('path');
const HERE = __dirname;
global.self = { postMessage: () => {} };
global.performance = require('perf_hooks').performance;
eval(fs.readFileSync(path.join(HERE, 'tworker.js'), 'utf8') + ';global.W = { buildModel, knDistM, generateReply, words, wIdf, setMbr: (g) => { MBR_GAMMA = g; }, encode, get V() { return V; }, tid: () => tid }');
const tok = JSON.parse(fs.readFileSync(path.join(HERE, 'tokens.json')));
const raw = fs.readFileSync(path.join(HERE, 'tokens.bin'));
self.onmessage({ data: { type: 'build', tok, ids: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length) } });
self.onmessage({ data: { type: 'rerank', weights: JSON.parse(fs.readFileSync(path.join(HERE, 'rerank.json'))) } });
const ids = new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
const back = W.buildModel(ids.slice().reverse(), W.V, 4, 'backward token');
const log = (s) => console.log(`[${(performance.now() / 1000).toFixed(0)}s] ${s}`);
log('models built');

const dialogues = tok.test.ids.map((d) => d.slice(1).map((i) => tok.vocab[i]).join('').split('\n').filter((l) => l.trim()));
const cut = Math.floor(dialogues.length * 0.8), cases = [];
for (let di = cut; di < dialogues.length && cases.length < 100; di++) {
  const lines = dialogues[di];
  for (let t = 1; t < lines.length && cases.length < 100; t += 4) if (lines[t].startsWith('Coda:'))
    cases.push({ text: lines.slice(Math.max(0, t - 8), t).join('\n') + '\nCoda:', real: lines[t].slice(5).trim(), msg: lines[t - 1].slice(4).trim() });
}

function topicF1(a, b) {
  const A = new Set(W.words(a)), B = new Set(W.words(b));
  let inter = 0, sa = 0, sb = 0;
  for (const w of A) { sa += W.wIdf(w); if (B.has(w)) inter += W.wIdf(w); }
  for (const w of B) sb += W.wIdf(w);
  return sa && sb ? 2 * inter / (sa + sb) : 0;
}
function backBits(text) {
  const t = W.encode(' ' + text).reverse(), hist = [W.tid().get('\n')];
  let bits = 0;
  for (const y of t) { bits -= Math.log2(W.knDistM(back, hist)[y]); hist.push(y); }
  return t.length ? bits / t.length : 0;
}
function run(name, opts) {
  let topic = 0, flu = 0, gen = 0, len = 0;
  const t0 = performance.now(), samples = [];
  for (const [i, c] of cases.entries()) {
    const r = opts.real ? { text: c.real } : W.generateReply(c.text, { ...opts, seed: i + 1, temp: 0.7, topP: 0.9, penalty: 0.7, max: 40 }).best;
    const n = W.words(r.text).length;
    topic += topicF1(r.text, c.real); flu += backBits(r.text); gen += n <= 2 ? 1 : 0; len += n;
    if (i < 4) samples.push(`    ${c.msg}  ->  ${r.text}`);
  }
  const k = cases.length;
  console.log(`${name.padEnd(34)} topic ${(topic / k).toFixed(3)}  fluency ${(flu / k).toFixed(2)} bits/token  generic ${(100 * gen / k).toFixed(0)}%  words ${(len / k).toFixed(1)}  (${((performance.now() - t0) / k).toFixed(0)} ms/reply)`);
  if (process.argv.includes('--show')) console.log(samples.join('\n'));
}
module.exports = { run };
if (require.main === module) {
  console.log(`${cases.length} test messages\n`);
  run('real human replies (reference)', { real: true });
  run('1 sample, nothing else', { k: 1 });
  run('12 samples + hints + reranker', { k: 12, hints: true, rerank: true });
  run('120 samples + hints + reranker', { k: 120, hints: true, rerank: true });
  run('  + beam + consensus', { k: 120, hints: true, rerank: true, beam: true, mbr: true });
  run('  + openers (all of 1, 2, 4)', { k: 120, hints: true, rerank: true, beam: true, mbr: true, openers: true });
}
module.exports.cases = cases;
module.exports.reply = (c, i) => W.generateReply(c.text, { seed: i + 1, temp: 0.7, topP: 0.9, penalty: 0.7, max: 40, k: 120, rerank: true, hints: true, beam: true, mbr: true, openers: true }).best.text;
