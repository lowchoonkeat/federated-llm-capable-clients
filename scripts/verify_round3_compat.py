"""Old behaviour unchanged: rerun one results_v3 judge group (AB2, d2, seed 110) from the
caches, in the same CPU / single-thread setting as round1.worker, and compare bit for bit.
Writes nothing. Usage: python scripts/verify_round3_compat.py"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import round2 as R2
from src import data as D
from src.llm import LLM, Encoder
from src.methods import run_method

_limits = threadpool_limits(1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True, warn_only=True)
ROOT, SEED = R2.ROOT, 110
cfg = R2.cfg_of(json.loads((ROOT / "results_v3" / "selected.json").read_text("utf8"))["judge"]["AB2"])


class CacheOnly(LLM):
    def _load(self):
        raise SystemExit("LLM cache miss: the prompts differ from the stored run")


data, oracle = D.load("d2", SEED)
parts = oracle.dirichlet_partition(D.N_CLIENTS["d2"], D.ALPHA, SEED)
res = run_method(cfg, data, parts, llm=CacheOnly("qwen3"), encoder=Encoder(device="cpu"),
                 seed=SEED, device="cpu")
[path] = (ROOT / "results_v3" / "preds").glob(f"judge_AB2_*_{SEED}.npz")
old = np.load(path)
for key, new in (("pred", res["pred"]), ("probs", res["probs"].astype(np.float32)),
                 ("pred_before", res["pred_before"]), ("mask", res["mask"])):
    same = np.array_equal(old[key], new)
    print(path.name, key, "identical" if same else "DIFFERENT")
    assert same
