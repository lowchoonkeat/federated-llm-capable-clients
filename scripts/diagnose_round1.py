"""Diagnosis only: D2, debug seeds 100-102. Truth is used for inspection, never for training."""
import os, sys, pathlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dataclasses import replace
import numpy as np, torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score
from src import data as D, fl
from src.llm import LLM, Encoder
from src.methods import METHODS, Config, run_method
threadpool_limits(1); torch.set_num_threads(4)
llm, enc = LLM("qwen3"), Encoder()
gmm0, avg0 = fl.gmm_clean_mask, fl.weighted_average
for seed in (100, 101, 102):
    data, orc = D.load("d2", seed); ytr, yte = orc._Oracle__y_train, orc._Oracle__y_test
    parts = orc.dirichlet_partition(50, D.ALPHA, seed)
    iid = [np.sort(a) for a in np.array_split(np.random.default_rng(seed).permutation(len(ytr)), 50)]
    from src.methods import Context, CallCounter
    zs = Context(data, llm, enc).zero_shot(data.train, CallCounter()).argmax(1)
    print(f"\n# seed {seed}: train LLM-label acc {np.mean(zs==ytr):.3f}; classes {len(data.classes)}; LLM label share top3 {np.sort(np.bincount(zs,minlength=len(data.classes))/len(zs))[-3:].round(3)}; median client n {np.median([len(p) for p in parts])}")
    Xt = torch.from_numpy(fl.build_features(enc(data.test.text), data.test.amount, data.test.direction))
    for name, cfg, pt, R in [("ZSD-FedAvg", Config(), parts, 30), ("ZSD-FedAvg r100", Config(), parts, 100),
            ("ZSD IID clients", Config(), iid, 30), ("ZSD central", Config(central=True), parts, 30),
            ("SUP", METHODS["SUP"], parts, 30), ("SUP r100", METHODS["SUP"], parts, 100),
            ("A-Fed", METHODS["A-Fed"], parts, 30), ("AB-noGMM", METHODS["AB-noGMM"], parts, 30), ("AB", METHODS["AB"], parts, 30)]:
        trace, masks = [], []
        def avg(states, coef):
            s = avg0(states, coef); m = fl.make_model(len(data.classes), 0); m.load_state_dict(s)
            p = fl.predict_proba(m, Xt).numpy().argmax(1)
            trace.append((f1_score(yte, p, average="macro", zero_division=0), len(np.unique(p)))); return s
        def gmm(l, s, **k):
            m = gmm0(l, s, **k); masks.append(m); return m
        fl.weighted_average, fl.gmm_clean_mask = avg, gmm
        st = torch.get_rng_state()
        r = run_method(cfg, data, pt, llm=llm, encoder=enc, seed=seed, sup_labels=ytr if cfg.true_labels else None, device="cpu", rounds=R)
        fl.weighted_average, fl.gmm_clean_mask = avg0, gmm0
        pick = [i for i in (1, 5, 6, 10, 15, 20, 30, 60, 100) if i <= R]
        print(f"{name:16s} F1 {orc.score(r['pred'])['macro_f1']:.3f} | " + " ".join(f"r{i}:{trace[i-1][0]:.2f}/{trace[i-1][1]}c" for i in pick), flush=True)
        if masks:
            m = np.concatenate(masks[:len(pt)]); ids = np.concatenate(pt); ok = zs[ids] == ytr[ids]
            maj = np.bincount(zs, minlength=len(data.classes)).argmax()
            print(f"   round-6 split: clean {m.mean():.2f}; P(right|clean) {ok[m].mean():.3f}; P(right|noisy) {ok[~m].mean():.3f}; share of right labels thrown out {1-m[ok].mean():.2f}; clean rate of top LLM class {m[zs[ids]==maj].mean():.2f} vs others {m[zs[ids]!=maj].mean():.2f}", flush=True)
