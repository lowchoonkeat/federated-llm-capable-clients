"""All protocol methods as one pipeline with switches. No ground truth in here:
`run_method` receives unlabelled Data; true train labels only for SUP."""
import copy
import hashlib
import re
from dataclasses import dataclass, replace

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from . import fl
from .llm import label_prompt, note_prompt

ROUNDS = 30
WARMUP = 5
CYCLES = (10, 20)
CYCLE_BUDGET = 0.15
TEST_BUDGET = 0.30
N_DEMOS = 4


@dataclass(frozen=True)
class Config:
    true_labels: bool = False
    gmm: bool = False
    select: str = "none"        # none | loss | actmx | rand | ent | fair | actm_b
    relabel: bool = False
    note: bool = False
    agg: str = "fedavg"         # fedavg | reliability | bheur
    mu: float = 0.0
    central: bool = False
    cascade: bool = False
    llm_only: bool = False
    # ---- added in improvement round 1; the defaults reproduce the frozen first version
    rounds: int = ROUNDS
    lr: float = 1e-3
    epochs: int = 2
    gmm_start: int = WARMUP         # robust training is on after this round
    cycles: tuple = CYCLES          # relabel / note cycles run at the end of these rounds
    prior_adjust: bool = False      # GMM losses from client-prior-corrected global probs
    noisy_kl: float = 0.5           # weight of the KL term on noisy samples
    b_entropy: float = 0.65         # entropy threshold of method B's trigger
    note_dropout: float = 0.5
    fuse: bool = False              # test time: fuse SLM and LLM probs on the selected 30%
    test_rule: str = ""             # "entmargin": use that test selection without fusing
    # ---- added in improvement round 2; the defaults reproduce round 1 and the first version
    note_all: bool = False          # Auto-Note every training transaction before training
    note_in_prompt: bool = False    # labelling prompts carry the note
    note_feature: bool = True       # notes are also SLM input features
    clean_agree: bool = False       # clean if GMM says so, or zero-shot and note labels agree
    cycle_budget: float = CYCLE_BUDGET
    test_budget: float = TEST_BUDGET
    # ---- added in improvement round 3; the default reproduces rounds 1 and 2
    la: float = 0.0                 # logit adjustment of the local cross-entropy


AB = Config(gmm=True, select="actmx", relabel=True, note=True, agg="reliability")
AFED = Config(gmm=True, select="loss", relabel=True)
METHODS = {
    "LLM0": Config(llm_only=True),
    "ZSD-FedAvg": Config(),
    "ZSD-FedProx": Config(mu=0.01),
    "FreeAL-C": replace(AFED, central=True),
    "A-Fed": AFED,
    "B-Auto": Config(select="actm_b", note=True, agg="bheur"),
    "AB": AB,
    "AB-rand": replace(AB, select="rand"),
    "AB-ent": replace(AB, select="ent"),
    "AB-fair": replace(AB, select="fair"),
    "AB-nonote": replace(AB, note=False),
    "AB-noagg": replace(AB, agg="fedavg"),
    "AB-noGMM": replace(AB, gmm=False),
    "Cascade": replace(AFED, cascade=True),
    "SUP": Config(true_labels=True),
}


def stable_seed(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16)


def with_note(text, note):
    return f"{text} (merchant purpose: {note})" if note else text


class CallCounter:
    """Logical LLM calls of one run (cache hits count)."""

    def __init__(self):
        self.label = self.note = 0
        self.unique = set()

    def add(self, kind, prompts):
        setattr(self, kind, getattr(self, kind) + len(prompts))
        self.unique.update((kind, p) for p in prompts)

    def snapshot(self):
        return {"llm_label_calls": self.label, "llm_note_calls": self.note,
                "llm_calls": self.label + self.note, "llm_calls_unique": len(self.unique)}


class Context:
    def __init__(self, data, llm, encoder):
        self.data, self.llm, self.encoder = data, llm, encoder
        self.C = len(data.classes)

    def zero_shot(self, rec, calls, notes=None):
        texts = rec.text if notes is None else [with_note(t, n) for t, n in zip(rec.text, notes)]
        prompts = [label_prompt(self.data.classes, t, a, d)
                   for t, a, d in zip(texts, rec.amount, rec.direction)]
        calls.add("label", prompts)
        return self.llm.label_probs(prompts, self.C)

    def notes(self, texts, calls):
        prompts = [note_prompt(t) for t in texts]
        calls.add("note", prompts)
        return self.llm.notes(prompts)


def fuse_probs(p_slm, p_llm):
    """Row-normalised geometric mean of the two class distributions."""
    p = np.sqrt(np.asarray(p_slm, np.float64) * np.asarray(p_llm, np.float64))
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-300, None)


def select(rule, probs, k, *, llm_pred=None, losses=None, conflict=None, candidates=None, rng=None,
           b_entropy=0.65):
    """Return up to k indices (within `probs`) chosen by the rule, among candidates."""
    n = len(probs)
    cand = np.arange(n) if candidates is None else np.asarray(candidates)
    if k <= 0 or len(cand) == 0:
        return np.zeros(0, dtype=np.int64)
    if rule == "rand":
        return np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))
    h, m = fl.norm_entropy(probs), fl.margin(probs)
    if rule == "loss":
        score = np.asarray(losses)
    elif rule == "ent" or rule == "fair":
        score = h
    elif rule == "entmargin":
        score = h + (1.0 - m)
    elif rule == "actmx":
        score = h + (1.0 - m) + (np.asarray(llm_pred) != probs.argmax(axis=1))
    elif rule == "actm_b":
        conflict = np.zeros(n, bool) if conflict is None else np.asarray(conflict, bool)
        score = h + (1.0 - m) + conflict
        cand = cand[((h >= b_entropy) | (m <= 0.15) | conflict)[cand]]
    else:
        raise ValueError(rule)
    ranked = cand[np.argsort(-score[cand], kind="stable")]
    if rule == "fair":          # round-robin over predicted / pseudo classes
        cls = probs.argmax(axis=1) if llm_pred is None else np.asarray(llm_pred)
        seen, order = {}, []
        for pos, i in enumerate(ranked):
            turn = seen.get(cls[i], 0)
            seen[cls[i]] = turn + 1
            order.append((turn, pos, i))
        ranked = np.asarray([i for _, _, i in sorted(order)], dtype=np.int64)
    return np.sort(ranked[:k])


def context_conflict(fit_rec, fit_labels, rec):
    """Method B's cross-context conflict proxy, fitted on pseudo-labels."""
    groups = {}
    for loc, acc, y in zip(fit_rec.location, fit_rec.account, fit_labels):
        if loc:
            groups.setdefault((loc, acc), []).append(int(y))
    dominant = {}
    for (loc, _), ys in groups.items():
        dominant.setdefault(loc, set()).add(int(np.bincount(ys).argmax()))
    bad = {loc for loc, s in dominant.items() if len(s) > 1}
    return np.asarray([loc in bad for loc in rec.location], dtype=bool)


def b_heuristic(before, after, notes, anchors, vectorizer):
    """Uncertainty change / lexical novelty / bounded note length (0.5/0.3/0.2)."""
    change = np.clip((fl.entropy(before) - fl.entropy(after)) / np.log(before.shape[1]), 0, 1)
    nv, av = vectorizer.transform(notes), vectorizer.transform(anchors)
    sim = np.asarray(nv.multiply(av).sum(axis=1)).ravel()
    tokens = np.asarray([len(re.findall(r"[A-Za-z0-9]+", s)) for s in notes])
    nonempty = tokens > 0
    score = 0.5 * change + 0.3 * np.clip(1 - sim, 0, 1) * nonempty + 0.2 * np.clip(tokens / 8, 0, 1)
    return np.clip(score, 0, 1)[nonempty]


def run_method(cfg, data, parts, *, llm, encoder, seed, sup_labels=None, device="cpu",
               rounds=None):
    rounds = cfg.rounds if rounds is None else rounds
    ctx = Context(data, llm, encoder)
    calls = CallCounter()
    train, test, C = data.train, data.test, ctx.C

    if cfg.llm_only:
        p = ctx.zero_shot(test, calls,
                          ctx.notes(test.text, calls) if cfg.note_in_prompt else None)
        snap = calls.snapshot()
        return {"pred": p.argmax(1), "probs": p, "calls": snap,
                "test_calls": {k: snap[k] for k in ("llm_calls", "llm_label_calls", "llm_note_calls")}}

    if cfg.central:
        parts = [np.arange(len(train))]

    emb = encoder(train.text)
    X_np = fl.build_features(emb, train.amount, train.direction)
    notes = np.full(len(train), "", dtype=object)
    noted_already = np.zeros(len(train), dtype=bool)    # a note was generated (maybe empty)
    if cfg.note and cfg.note_all:
        notes[:] = np.asarray(ctx.notes(train.text, calls), dtype=object)
        noted_already[:] = True
    zs = agree = None               # zs: the LLM's initial labels
    if cfg.true_labels:
        pseudo = np.asarray(sup_labels).copy()
    else:
        if cfg.note_in_prompt:
            zs = ctx.zero_shot(train, calls, notes).argmax(1)
            if cfg.clean_agree:     # the only extra cost of this option
                agree = ctx.zero_shot(train, calls).argmax(1) == zs
        else:
            zs = ctx.zero_shot(train, calls).argmax(1)
        pseudo = zs.copy()
    initial = pseudo.copy()
    relabelled = np.zeros(len(train), dtype=bool)
    X = torch.from_numpy(X_np).to(device)
    queried = np.zeros(len(train), dtype=bool)

    def put_notes(idx):
        if len(idx):
            fl.set_notes(X, torch.from_numpy(idx).to(device),
                         torch.from_numpy(encoder(list(notes[idx]))).to(device))

    if cfg.note and cfg.note_all and cfg.note_feature:
        put_notes(np.flatnonzero(notes != ""))
    model = fl.make_model(C, seed, device)
    weight_log = []
    max_budget_used = []
    counts = np.asarray([len(p) for p in parts])
    index = [torch.from_numpy(np.asarray(p)).to(device) for p in parts]
    gmm_first = None                # diagnostics only: split of the first robust round

    for rnd in range(1, rounds + 1):
        y = torch.from_numpy(pseudo).long().to(device)
        states, agreement, heur = [], [], []
        vectorizer = None
        if cfg.agg == "bheur" and (queried.any() or cfg.note_all):
            vectorizer = TfidfVectorizer().fit(list(train.text) + [n for n in notes if n])
        for k, ids in enumerate(parts):
            xk, yk = X[index[k]], y[index[k]]
            gp = fl.predict_proba(model, xk)
            agreement.append(float((gp.argmax(1) == yk).float().mean()))
            clean = None
            if cfg.gmm and rnd > cfg.gmm_start:
                lp = fl.prior_adjust(gp) if cfg.prior_adjust else gp
                losses = -torch.log(lp.gather(1, yk[:, None]).clamp_min(1e-12)).squeeze(1)
                clean = torch.from_numpy(fl.gmm_clean_mask(
                    losses.cpu().numpy(), stable_seed(seed, rnd, k) % 100000)).to(device)
                if agree is not None:
                    clean = clean | torch.from_numpy(agree[ids] & ~relabelled[ids]).to(device)
                if rnd == cfg.gmm_start + 1:
                    if gmm_first is None:
                        gmm_first = {"round": rnd, "pseudo": pseudo.copy(),
                                     "clean": np.zeros(len(train), dtype=bool)}
                    gmm_first["clean"][ids] = clean.cpu().numpy()
            local = copy.deepcopy(model)
            fl.local_train(local, xk, yk, seed=stable_seed("train", seed, rnd, k),
                           clean=clean, global_probs=gp if clean is not None else None, mu=cfg.mu,
                           lr=cfg.lr, epochs=cfg.epochs, noisy_kl=cfg.noisy_kl,
                           note_dropout=cfg.note_dropout, la=cfg.la)
            states.append({n: v.detach().clone() for n, v in local.state_dict().items()})
            if cfg.agg == "bheur":
                noted = ids[(queried[ids] | cfg.note_all) & (notes[ids] != "")]
                value = None
                if len(noted) and vectorizer is not None:
                    bare = fl.build_features(emb[noted], train.amount[noted], train.direction[noted])
                    before = fl.predict_proba(model, torch.from_numpy(bare).to(device)).cpu().numpy()
                    after = fl.predict_proba(local, X[torch.from_numpy(noted).to(device)]).cpu().numpy()
                    h = b_heuristic(before, after, list(notes[noted]), list(train.text[noted]),
                                    vectorizer)
                    value = float(h.mean()) if len(h) else None
                heur.append(value)
        if rnd <= WARMUP or cfg.agg == "fedavg":
            mult = np.ones(len(parts))
        elif cfg.agg == "reliability":
            mult = fl.reliability_multipliers(counts, agreement)
        else:
            mult = fl.heuristic_multipliers(heur)
        coef, mult = fl.bounded_coefficients(counts, mult)
        weight_log.append((rnd, mult, coef))
        model.load_state_dict(fl.weighted_average(states, coef))

        if rnd in cfg.cycles and cfg.select != "none":
            cycle = cfg.cycles.index(rnd)
            P = fl.predict_proba(model, X).cpu().numpy().astype(np.float64)
            conflict = context_conflict(train, pseudo, train) if cfg.select == "actm_b" else None
            updates = {}
            for k, ids in enumerate(parts):
                p, lab = P[ids], pseudo[ids]
                losses = -np.log(np.clip(p[np.arange(len(ids)), lab], 1e-12, 1))
                split_losses = losses
                if cfg.prior_adjust:
                    adj = fl.prior_adjust(p)
                    split_losses = -np.log(np.clip(adj[np.arange(len(ids)), lab], 1e-12, 1))
                clean = (fl.gmm_clean_mask(split_losses, stable_seed(seed, rnd, k) % 100000)
                         if cfg.gmm else np.ones(len(ids), bool))
                if cfg.gmm and agree is not None:
                    clean = clean | (agree[ids] & ~relabelled[ids])
                pool = []       # one smallest-loss clean sample per class, this client only
                for c in np.unique(lab[clean]):
                    members = np.flatnonzero(clean & (lab == c))
                    pool.append(ids[members[np.argmin(losses[members])]])
                pool = np.asarray(pool, dtype=np.int64)
                budget = int(np.ceil(cfg.cycle_budget * len(ids)))
                chosen = select(cfg.select, p, budget,
                                llm_pred=(zs[ids] if cfg.select == "actmx" else
                                          lab if cfg.select == "fair" else None),
                                losses=losses,
                                conflict=None if conflict is None else conflict[ids],
                                candidates=np.flatnonzero(~queried[ids]),
                                rng=np.random.default_rng(stable_seed("rand", seed, cycle, k)),
                                b_entropy=cfg.b_entropy)
                gidx = ids[chosen]
                max_budget_used.append((len(gidx), budget))
                if len(gidx) == 0:
                    continue
                queried[gidx] = True
                if cfg.note:
                    new = gidx[~noted_already[gidx]]
                    if len(new):
                        notes[new] = np.asarray(ctx.notes(train.text[new], calls), dtype=object)
                        noted_already[new] = True
                if cfg.relabel:
                    def shown(i):
                        return (with_note(train.text[i], notes[i]) if cfg.note_in_prompt
                                else train.text[i])
                    prompts = []
                    for i in gidx:
                        cand = pool[pool != i]
                        demos = []
                        if len(cand):
                            sim = emb[cand] @ emb[i]
                            for j in cand[np.argsort(-sim, kind="stable")[:N_DEMOS]]:
                                demos.append((shown(j), train.amount[j],
                                              train.direction[j], int(pseudo[j])))
                        prompts.append(label_prompt(data.classes, shown(i), train.amount[i],
                                                    train.direction[i], demos))
                    calls.add("label", prompts)
                    updates.update(zip(gidx.tolist(), llm.label_probs(prompts, C).argmax(1).tolist()))
            for i, v in updates.items():      # replace after all clients built their prompts
                pseudo[i] = v
                relabelled[i] = True
            if cfg.note and cfg.note_feature:
                put_notes(np.flatnonzero(queried & (notes != "")))

    # ---------------------------------------------------------------- test time
    q = np.flatnonzero(queried)
    out = {"weight_log": weight_log, "budget_used": max_budget_used, "queried": q,
           "train_initial": initial[q], "train_final": pseudo[q], "parts": parts}
    if gmm_first is not None:
        out["gmm_first"] = gmm_first
    before_test = calls.snapshot()
    test_emb = encoder(test.text)
    Xt = torch.from_numpy(fl.build_features(test_emb, test.amount, test.direction)).to(device)
    P0 = fl.predict_proba(model, Xt).cpu().numpy().astype(np.float64)
    budget = int(np.ceil(cfg.test_budget * len(test)))

    def with_notes(chosen, texts):
        xn = Xt.clone()
        if len(chosen):
            kept = [j for j, s in enumerate(texts) if s]
            if kept:
                fl.set_notes(xn, torch.from_numpy(chosen[kept]).to(device),
                             torch.from_numpy(encoder([texts[j] for j in kept])).to(device))
        return fl.predict_proba(model, xn).cpu().numpy().astype(np.float64)

    pred, probs = P0.argmax(1), P0
    mask = np.zeros(len(test), dtype=bool)
    if cfg.cascade:
        zp = ctx.zero_shot(test, calls)
        chosen = select("actmx", P0, budget, llm_pred=zp.argmax(1))
        probs = P0.copy()
        probs[chosen] = zp[chosen]
        pred, mask[chosen] = probs.argmax(1), True
    elif cfg.fuse or cfg.test_rule == "entmargin":
        chosen = select("entmargin", P0, budget)
        texts = None
        if cfg.note and (cfg.note_feature or (cfg.fuse and cfg.note_in_prompt)):
            texts = ctx.notes(test.text[chosen], calls) if len(chosen) else []
        probs = (with_notes(chosen, texts) if texts is not None and cfg.note_feature
                 else P0.copy())
        if cfg.fuse and len(chosen):
            zp = ctx.zero_shot(test.take(chosen), calls,        # selected samples only
                               texts if cfg.note_in_prompt else None)
            probs[chosen] = fuse_probs(probs[chosen], zp)
        pred, mask[chosen] = probs.argmax(1), True
    elif cfg.note:
        cheap_calls = copy.deepcopy(calls)
        llm_pred = None
        if cfg.select == "actmx":
            llm_pred = ctx.zero_shot(test, calls).argmax(1)
        elif cfg.select == "fair":
            llm_pred = P0.argmax(1)
        conflict = context_conflict(train, pseudo, test) if cfg.select == "actm_b" else None
        chosen = select(cfg.select, P0, budget, llm_pred=llm_pred, conflict=conflict,
                        rng=np.random.default_rng(stable_seed("rand-test", seed)),
                        b_entropy=cfg.b_entropy)
        probs = with_notes(chosen, ctx.notes(test.text[chosen], calls) if len(chosen) else [])
        pred, mask[chosen] = probs.argmax(1), True
        if cfg == METHODS["AB"]:
            cheap = select("entmargin", P0, budget)
            p2 = with_notes(cheap, ctx.notes(test.text[cheap], cheap_calls) if len(cheap) else [])
            m2 = np.zeros(len(test), dtype=bool)
            m2[cheap] = True
            out["testcheap"] = {"pred": p2.argmax(1), "probs": p2, "pred_before": P0.argmax(1),
                                "mask": m2, "calls": cheap_calls.snapshot()}
    out.update(pred=pred, probs=probs, pred_before=P0.argmax(1), mask=mask, calls=calls.snapshot())
    out["test_calls"] = {k: out["calls"][k] - before_test[k]
                         for k in ("llm_calls", "llm_label_calls", "llm_note_calls")}
    return out
