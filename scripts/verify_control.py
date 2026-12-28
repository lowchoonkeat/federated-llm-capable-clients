"""Independent check of the two-call control from preds: F1, stratified cluster bootstrap, group-swap permutation, Holm; plus post hoc one-call free-generation."""
import sys, pathlib, re; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import f1_score
from src import data as D
from src.llm import LLM, label_prompt, note_prompt
from src.methods import with_note
P = pathlib.Path("results_control/preds"); T = ["lt_j1", "lt_j2"]; C = ["COT24", "REWRITE", "REVIEW", "REORDER"]; M = ["ZERO", "NOTE"]+C+["COT128", "SHAM"]
S = {}; Lm = LLM("qwen3")
def cm_f1(c): tp = np.einsum("...ii->...i", c); return (2*tp/np.maximum(c.sum(-1)+c.sum(-2), 1)).mean(-1)
for t in T:
    d = D.load_table(t); cl = sorted(d.label.unique()); y = d.label.map({c: i for i, c in enumerate(cl)}).to_numpy(); g = np.unique(d.group, return_inverse=True)[1]
    z = {m: np.load(P/f"{t}_{m}.npz", allow_pickle=True) for m in M}; S[t] = (cl, y, g, z)
    for m in M: assert (z[m]["probs"].argmax(1) == z[m]["pred"]).all() and len(y) == len(z[m]["pred"])
    print(t, {m: round(f1_score(y, z[m]["pred"], average="macro"), 4) for m in M})
    # prompts rebuilt from the plan must reproduce the stored probabilities from cache
    def cached(ps): 
        k = [Lm._key("label:16", p) for p in ps]; h = Lm.cache.get(sorted(set(k))); assert all(x in h for x in k); return np.stack([h[x] for x in k])
    head = lambda x: f"Think about which category this bank transaction belongs to.\n\nCategories: {', '.join(cl)}\n\nDescription: {x}\n\n"
    gen = dict(COT24=("note", [head(x)+"Give your reasoning in one short phrase. Reply with the phrase only." for x in d.text], "reasoning"),
      COT128=("note:128", [head(x)+"Reason step by step in at most three short sentences. Reply with the reasoning only." for x in d.text], "reasoning"),
      REWRITE=("note", ["Rewrite this bank transaction description as plain, readable words. Expand abbreviations but do not add any other information. Reply with the rewritten description only.\n\nDescription: "+x for x in d.text], "plain wording"),
      NOTE=("note", [note_prompt(x) for x in d.text], "merchant purpose"))
    for m, (k, ps, tag) in gen.items():
        ks = [Lm._key(k, p) for p in ps]; h = Lm.cache.get(sorted(set(ks))); o = [re.sub(r"\s*\n\s*", " ", h[x]) for x in ks]
        q = cached([label_prompt(cl, f"{x} ({tag}: {n})" if n else x, 0, 0) for x, n in zip(d.text, o)]); print("  ", m, "text same", np.mean([a == b for a, b in zip(o, z[m]["generated"])]), "max prob diff", np.abs(q-z[m]["probs"]).max())
    a = cached([label_prompt(cl, x, 0, 0) for x in d.text]); r = cached([label_prompt(cl[::-1], x, 0, 0) for x in d.text])[:, ::-1]
    e = "Reply with only the letter of the category."
    rv = cached([label_prompt(cl, x, 0, 0).replace(e, f"A first pass chose: {'ABCDEFGHIJKLMNOP'[i]}. {cl[i]}\nCheck whether this is correct and choose the best category.\n\n{e}") for x, i in zip(d.text, a.argmax(1))])
    print("   ZERO/REORDER/REVIEW diff", *(np.abs(u-z[m]["probs"]).max() for u, m in ((a, "ZERO"), ((a+r)/2, "REORDER"), (rv, "REVIEW"))), "REVIEW==ZERO preds", (rv.argmax(1) == a.argmax(1)).mean())
    dn = z["SHAM"][[k for k in z["SHAM"].files if "donor" in k][0]]; print("   sham ok", (g[dn] != g).all(), "same class donor", (y[dn] == y).mean())
    for m in ("COT24", "COT128"):   # post hoc: class name in the first call alone
        lab = []
        for s in z[m]["generated"]:
            s = str(s).lower().strip(" ."); hit = [i for i, c in enumerate(cl) if s == c.lower()] or [i for i, c in enumerate(cl) if re.search(r"\b"+re.escape(c.lower())+r"\b", s)]; lab.append(hit[0] if len(hit) == 1 else -1)
        lab = np.array(lab); fb = np.where(lab < 0, a.argmax(1), lab); print(f"   {m} first call alone: names one class {(lab>=0).mean():.3f}, F1 (else ZERO) {f1_score(y, fb, average='macro'):.4f}; agrees with final {(fb==z[m]['pred']).mean():.3f}")
rng = np.random.default_rng(99); B = 4000; ps = {}
for c in C+["COT128", "ZERO", "SHAM"]:
    ob, bo, pe = [], np.zeros(B), np.zeros(B)
    for t in T:
        cl, y, g, z = S[t]; G = g.max()+1; gy = np.zeros(G, int); gy[g] = y
        A = np.zeros((2, G, 16)); [np.add.at(A[i], (g, z[m]["pred"]), 1) for i, m in enumerate(("NOTE", c))]
        W = np.zeros((B, G)); 
        for k in range(16): ix = np.flatnonzero(gy == k); W[:, ix] = rng.multinomial(len(ix), np.ones(len(ix))/len(ix), size=B)
        cm = lambda w, X: np.stack([w[:, gy == k]@X[gy == k] for k in range(16)], 1)
        one = np.ones((1, G)); ob.append(float(cm_f1(cm(one, A[0]))[0]-cm_f1(cm(one, A[1]))[0])); bo += (cm_f1(cm(W, A[0]))-cm_f1(cm(W, A[1])))/2
        s = rng.integers(0, 2, (B, G)).astype(float); pe += (cm_f1(cm(s, A[0])+cm(1-s, A[1]))-cm_f1(cm(1-s, A[0])+cm(s, A[1])))/2
    o = np.mean(ob); ps[c] = ((np.abs(pe) >= abs(o)-1e-12).sum()+1)/(B+1); print(f"NOTE-{c:8s}{o:+.4f} [{np.quantile(bo,.025):+.4f},{np.quantile(bo,.975):+.4f}] j1 {ob[0]:+.4f} j2 {ob[1]:+.4f} p={ps[c]:.4f}")
