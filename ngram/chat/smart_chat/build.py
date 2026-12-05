#!/usr/bin/env python3
"""Build the Coda 0 smart-template chat page's model (model.json + model.bin) from SODA.

Templates are whole training replies with copy slots (words repeated from the conversation) and typed slots (words
rarer than the 1,000 most common, as their kind), grouped as in chat/smarter_templates.py; the top T groups are the
templates, each kept as one real reply of its most common form, with its slots marked. A chooser (message words ->
tanh hidden -> template) picks one; a filler (message words + slot kind + template words beside the slot -> word of
that kind) fills each typed slot; the page fills copy slots with the rarest uncommon word of the conversation.

  python3 -I chat/smart_chat/build.py soda_docs.txt [n_conversations]
"""
import collections, json, os, re, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from scale_templates import Grouper, load, SEED, log  # noqa: E402
from smarter_templates import abstract, pairs_of, toks, kind_name, Filler, COPY, OOV, MSG_V  # noqa: E402
import word_kinds  # noqa: E402

N_LIT, T, KINDS, HC, HF = 1000, 1000, 200, 128, 64
EXTRA_FROM = 200_000_000  # the training sample reads the first n_conversations x 4,000 bytes
SURFACE = re.compile(r"[A-Za-z']+|\d+")


class Chooser(torch.nn.Module):
    def __init__(self, V, H, T):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)
        self.b1 = torch.nn.Parameter(torch.zeros(H))
        self.out = torch.nn.Linear(H, T)

    def forward(self, idx, off):
        return self.out(torch.tanh(self.emb(idx, off) + self.b1))


def main():
    path = sys.argv[1]
    n_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    torch.set_num_threads(4)
    convs = load(path, n_docs)
    held = set(np.random.default_rng(SEED).permutation(len(convs))[: len(convs) // 10])
    train_c = [c for i, c in enumerate(convs) if i not in held]
    test_c = [c for i, c in enumerate(convs) if i in held]
    tr = [(set(h), m, r) for h, m, r in pairs_of(train_c)]
    te = [(set(h), m, r) for h, m, r in pairs_of(test_c)]
    extra = word_kinds.extra_convs(path, start=EXTRA_FROM)
    train_text = [t for c in train_c for t in c]
    kind, vocab = word_kinds.new_kinds(train_text, [t for c in extra for t in c], KINDS)
    rank = {w: i for i, w in enumerate(vocab)}
    log(f"{len(tr):,} training replies, {len(te):,} held out; {len(kind):,} words in {KINDS} kinds; {sum(map(len, extra)):,} extra turns")

    # templates: whole replies, abstracted; groups as before; one real reply of each group's most common form
    forms_tr = [abstract(toks(r), have, N_LIT, rank, kind)[0] for have, m, r in tr]
    original = {}
    for (have, m, r), f in zip(tr, forms_tr):
        original.setdefault(f, (have, r))
    keys = collections.Counter(forms_tr)
    g = Grouper(keys); n_groups = g.cluster(keys)
    y_tr = np.array([g.form_rank[f] for f in forms_tr])
    y_te = g.ranks([abstract(toks(r), have, N_LIT, rank, kind)[0] for have, m, r in te])
    cover = float(((y_te >= 0) & (y_te < T)).mean())
    log(f"{n_groups:,} groups; the top {T:,} cover {cover:.1%} of held-out replies")

    # display casing of slot words: their most common written form in the training text
    surf = collections.Counter(m.group() for x in train_text for m in SURFACE.finditer(x))
    best_case = {}
    for s_, c in surf.most_common():
        best_case.setdefault(s_.lower(), s_)

    allowed = [w for w in sorted(kind, key=lambda w: rank[w]) if rank[w] >= N_LIT]
    aid = {w: i for i, w in enumerate(allowed)}
    msg_vocab = {w: i for i, w in enumerate(vocab[:MSG_V])}
    nbs = {w: i for i, w in enumerate(vocab[:MSG_V] + [kind_name(k) for k in range(KINDS)] + [COPY, OOV, "#", "<s>", "</s>"])}
    nb_id = lambda t: nbs.get(t, len(nbs))
    def msg_ids(m):
        return sorted({msg_vocab[w] for w in toks(m) if w in msg_vocab}) or [MSG_V]

    def slot_template(have, reply):
        """A real reply as text pieces and slots: {"c": 1} copy, {"k": kind, "l": left, "r": right} typed."""
        ms = list(SURFACE.finditer(reply))
        low = ["#" if m.group().isdigit() else m.group().lower() for m in ms]
        if low != toks(reply):
            return None
        out, kinds_at, types = [], {}, []
        for i, t in enumerate(low):
            if t == "#" or rank.get(t, 1 << 30) < N_LIT:
                types.append("lit"); out.append(t)
            elif t in have and len(t) > 1:
                types.append("copy")
                if not out or out[-1] != COPY:
                    out.append(COPY)
            elif t in kind and t in aid:
                types.append("kind"); kinds_at[i] = len(out); out.append(kind_name(kind[t]))
            else:
                types.append("lit"); out.append(OOV)  # too rare for a kind: the real word stays
        pieces, pos, i = [], 0, 0
        while i < len(ms):
            if types[i] == "lit":
                i += 1; continue
            pieces.append(reply[pos:ms[i].start()])
            if types[i] == "copy":
                j = i
                while j + 1 < len(ms) and types[j + 1] == "copy":
                    j += 1
                pieces.append({"c": 1}); pos = ms[j].end(); i = j + 1
            else:
                q = kinds_at[i]
                pieces.append({"k": kind[low[i]], "l": nb_id(out[q - 1] if q else "<s>"),
                               "r": nb_id(out[q + 1] if q + 1 < len(out) else "</s>"), "w": low[i]})
                pos = ms[i].end(); i += 1
        pieces.append(reply[pos:])
        return [p for p in pieces if p != ""]

    templates = []
    for r_ in range(T):
        have, reply = original[g.example[r_]]
        st = slot_template(have, reply)
        if st is None:
            st = [reply]
        templates.append({"p": st, "n": int(g.size[r_])})

    # chooser: message words -> template (pairs whose reply's template is among the top T)
    def bags(ms):
        idx, off = [], []
        for m in ms:
            off.append(len(idx)); idx += msg_ids(m)
        return torch.tensor(idx), torch.tensor(off)
    d_tr = [(m, int(y)) for (_, m, _), y in zip(tr, y_tr) if y < T]
    d_te = [(m, int(y)) for (_, m, _), y in zip(te, y_te) if 0 <= y < T]
    torch.manual_seed(SEED)
    ch = Chooser(MSG_V, HC, T)
    opt = torch.optim.Adam(ch.parameters(), lr=3e-3, weight_decay=1e-6)
    for ep in range(6):
        perm = np.random.default_rng(ep).permutation(len(d_tr))
        for b in range(0, len(perm), 512):
            bt = [d_tr[k] for k in perm[b:b + 512]]
            i, o = bags([m for m, _ in bt])
            loss = torch.nn.functional.cross_entropy(ch(i, o), torch.tensor([y for _, y in bt]))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        i, o = bags([m for m, _ in d_te]); z = ch(i, o); y = torch.tensor([y for _, y in d_te])
        top1 = float((z.argmax(1) == y).float().mean()); top5 = float((z.topk(5, 1).indices == y[:, None]).any(1).float().mean())
    majority = float(np.mean([yy == 0 for _, yy in d_te]))
    log(f"chooser: {len(d_tr):,} training pairs; held out: right template {top1:.1%} (top 5: {top5:.1%}; always the most common: {majority:.1%})")

    # filler: as in chat/smarter_templates.py (extra conversations once, then the corpus's own replies twice)
    def slot_examples(pairs):
        ids, starts, ex = [], [], []
        for p, (have, m, r) in enumerate(pairs):
            starts.append(len(ids)); ids += msg_ids(m)
            for k, w, lt, rt in abstract(toks(r), have, N_LIT, rank, kind)[1]:
                if k >= 0 and w in aid:
                    ex.append((p, k, nb_id(lt), nb_id(rt), aid[w]))
        starts.append(len(ids))
        return np.array(ids, np.int64), np.array(starts, np.int64), np.array(ex, np.int64).reshape(-1, 5)
    ids_c, st_c, ex_c = slot_examples(tr)
    ids_x, st_x, ex_x = slot_examples(pairs_of(extra))
    ids_all = np.concatenate([ids_c, ids_x]); st_all = np.concatenate([st_c[:-1], st_x + len(ids_c)])
    ex_x = ex_x + np.array([len(st_c) - 1, 0, 0, 0, 0])
    ex_x = ex_x[np.random.default_rng(SEED).permutation(len(ex_x))[:2_000_000]]
    members = torch.zeros(KINDS, len(allowed), dtype=torch.bool)
    for w in allowed:
        members[kind[w], aid[w]] = True
    torch.manual_seed(SEED)
    fl = Filler(MSG_V, len(nbs) + 1, KINDS, len(allowed), H=HF)
    opt = torch.optim.Adam(fl.parameters(), lr=2e-3)
    def batch(e):
        segs = [ids_all[st_all[p]:st_all[p + 1]] for p in e[:, 0]]
        off = np.cumsum([0] + [len(s) for s in segs[:-1]])
        t = torch.from_numpy(e)
        z = fl(torch.from_numpy(np.concatenate(segs)), torch.from_numpy(off), t[:, 1], t[:, 2], t[:, 3])
        return z.masked_fill(~members[t[:, 1]], -1e9), t[:, 4]
    for ep, data in enumerate([np.concatenate([ex_c, ex_x]), ex_c, ex_c]):
        perm = np.random.default_rng(ep).permutation(len(data))
        for b in range(0, len(perm), 2048):
            z, y = batch(data[perm[b:b + 2048]])
            loss = torch.nn.functional.cross_entropy(z, y)
            opt.zero_grad(); loss.backward(); opt.step()
        log(f"filler pass {ep + 1}/3 done ({len(data):,} slot words)")
    # held-out slot words filled right
    ids_t, st_t, ex_t = slot_examples(te)
    with torch.no_grad():
        segs = [ids_t[st_t[p]:st_t[p + 1]] for p in ex_t[:, 0]]
        off = np.cumsum([0] + [len(s) for s in segs[:-1]]); t = torch.from_numpy(ex_t)
        z = fl(torch.from_numpy(np.concatenate(segs)), torch.from_numpy(off), t[:, 1], t[:, 2], t[:, 3]).masked_fill(~members[t[:, 1]], -1e9)
        slot_acc = float((z.argmax(1) == t[:, 4]).float().mean())
    log(f"filler: held-out slot words right {slot_acc:.1%}")

    # export: matrices as int8 with a float32 scale per row (model.bin), the rest as JSON
    mats, scales, q8 = {}, [], []
    def put(name, W):
        W = W.detach().float().numpy()
        s = np.abs(W).max(1) / 127 + 1e-12
        mats[name] = {"rows": W.shape[0], "cols": W.shape[1], "s": sum(len(x) for x in scales), "q": sum(len(x) for x in q8)}
        scales.append(s.astype(np.float32)); q8.append(np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8).ravel())
    put("c_emb", ch.emb.weight); put("c_out", ch.out.weight)
    put("f_emb", fl.emb.weight); put("f_kind", fl.kind.weight); put("f_left", fl.left.weight); put("f_right", fl.right.weight)
    put("f_out", fl.out.weight)
    sc = np.concatenate(scales); qq = np.concatenate(q8)
    with open(os.path.join(HERE, "model.bin"), "wb") as fh:
        fh.write(sc.tobytes()); fh.write(qq.tobytes())
    by_kind = collections.defaultdict(list)
    for w in allowed:
        by_kind[kind[w]].append(aid[w])
    rnd = lambda v: [round(float(x), 4) for x in v]
    meta = {
        "n_scales": len(sc), "mats": mats,
        "c_b1": rnd(ch.b1), "c_bout": rnd(ch.out.bias), "f_bout": rnd(fl.out.bias),
        "vocab": vocab[:MSG_V], "n_lit": N_LIT,
        "words": [best_case.get(w, w) for w in allowed], "members": [by_kind[k] for k in range(KINDS)],
        "kind_label": ["/".join(allowed[a] for a in by_kind[k][:3]) for k in range(KINDS)],
        "templates": templates,
        "eval": {"cover": cover, "top1": top1, "top5": top5, "majority": majority, "slot_acc": slot_acc,
                 "train_pairs": len(tr), "conversations": len(convs), "extra_turns": sum(map(len, extra)), "groups": n_groups},
        "params": int(sum(p.numel() for p in ch.parameters()) + sum(p.numel() for p in fl.parameters())),
    }
    with open(os.path.join(HERE, "model.json"), "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    log(f"wrote model.json ({os.path.getsize(os.path.join(HERE, 'model.json')) / 1e6:.1f} MB) and model.bin "
        f"({os.path.getsize(os.path.join(HERE, 'model.bin')) / 1e6:.1f} MB); {meta['params']:,} params")
    for t_ in templates[:25]:
        print("   ", "".join(p if isinstance(p, str) else ("{copy}" if "c" in p else "{" + meta["kind_label"][p["k"]] + "}") for p in t_["p"]))


if __name__ == "__main__":
    main()
