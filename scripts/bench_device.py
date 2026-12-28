"""Time the SLM federated training on CPU vs GPU (debug seed 100). The LLM is
replaced by a deterministic stub so only SLM / GMM / selection work is timed."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D
from src.llm import Encoder
from src.methods import METHODS, run_method


class StubLLM:
    def label_probs(self, prompts, n):
        idx = [int(hashlib.sha256(p.encode()).hexdigest()[:6], 16) % n for p in prompts]
        p = np.full((len(prompts), n), 0.01, np.float32)
        p[np.arange(len(prompts)), idx] = 1
        return p / p.sum(1, keepdims=True)

    def notes(self, prompts):
        return ["a shop selling goods"] * len(prompts)


def main():
    encoder = Encoder()
    result = {"unit": "seconds per run (30 rounds), debug seed 100", "runs": {}}
    configs = [("cpu", 1), ("cpu", 4), ("cuda", 4)]
    limits = threadpool_limits(1)   # sklearn/OpenMP oversubscription off (as in run.py)
    for name in ["d1", "d2"]:
        data, oracle = D.load(name, 100)
        parts = oracle.dirichlet_partition(D.N_CLIENTS[name], D.ALPHA, 100)
        encoder(data.train.text), encoder(data.test.text)
        for method in ["SUP", "AB"]:
            for device, threads in configs:
                torch.set_num_threads(threads)
                if device == "cuda":   # warm up
                    torch.ones(8, device="cuda").sum().item()
                t = time.time()
                run_method(METHODS[method], data, parts, llm=StubLLM(), encoder=encoder, seed=100,
                           sup_labels=oracle.train_labels_for_sup() if method == "SUP" else None,
                           device=device)
                key = f"{name}/{method}/{device}-{threads}threads"
                result["runs"][key] = round(time.time() - t, 2)
                print(key, result["runs"][key], flush=True)
    result["chosen"] = {}
    for name in ["d1", "d2"]:
        total = {f"{d}-{n}": round(sum(v for k, v in result["runs"].items()
                                        if k.startswith(name) and k.endswith(f"{d}-{n}threads")), 2)
                 for d, n in configs}
        result[f"total_{name}"] = total
        device, threads = min(total, key=total.get).split("-")
        result["chosen"][name] = {"device": device, "torch_threads": int(threads)}
    result["gpu_name"] = torch.cuda.get_device_name(0)
    (ROOT / "results" / "device_benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
