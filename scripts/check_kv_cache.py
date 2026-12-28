"""Compare cached-prefix scoring with a plain full forward pass; also a no-category control."""
import inspect, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from src.llm import LLM, LETTERS, label_prompt
from src import data as D
data, _ = D.load("d1", 100)          # debug seed; labels are not used
llm = LLM("qwen3"); llm._load()
sig = inspect.signature(llm.model.forward).parameters
print("forward params:", list(sig))
r = data.train; idx = np.random.default_rng(0).choice(len(r), 60, replace=False)
P = [label_prompt(data.classes, r.text[i], r.amount[i], r.direction[i]) for i in idx]
ids = [llm.tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:len(data.classes)]]
def plain(ps):
    out = []
    with torch.inference_mode():
        for p in ps:
            t = llm.tok(llm._chat(p), return_tensors="pt", add_special_tokens=False).to("cuda")
            out.append(torch.softmax(llm.model(**t, logits_to_keep=1).logits[0, -1, ids].float(), -1).cpu().numpy())
    return np.stack(out)
full = plain(P)
with torch.inference_mode():
    cached = np.concatenate([torch.softmax(llm._next_logits(P[i:i+24])[:, ids].float(), -1).cpu().numpy() for i in range(0, 60, 24)])
stored = llm.label_probs(P, len(data.classes))
suffix = plain([p[p.index("\nTransaction:"):] for p in P])
def cmp(n, a): print(f"{n}: label agreement with full {np.mean(a.argmax(1)==full.argmax(1)):.3f}, max|dp| {np.abs(a-full).max():.4f}, mean|dp| {np.abs(a-full).mean():.5f}")
cmp("cached path", cached); cmp("sqlite stored", stored); cmp("control: no category list", suffix)
for i in range(6): print(r.text[idx[i]], "|", data.classes[full[i].argmax()], "|", data.classes[cached[i].argmax()])
