"""Control experiment (CONTROL_PLAN.md): "write a note then classify" against other two-call
schemes, on the full lt_j1 / lt_j2 tables. Nothing here reads a true label: only the sorted
class names, the transaction text and the merchant group (for the SHAM constraint) are used.
Scoring is done by control_two_call_report.py. Resumable (LLM cache + one npz per cell).
Usage: python scripts/control_two_call.py --smoke   # format check on lt_dev[:60], no scores
       python scripts/control_two_call.py
"""
import argparse
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.llm import LETTERS, LLM, label_prompt, note_prompt
from src.methods import with_note

OUT = ROOT / "results_control"
TABLES = ("lt_j1", "lt_j2")
METHODS = ("ZERO", "NOTE", "COT24", "REWRITE", "REVIEW", "REORDER", "COT128", "SHAM")
TAGS = {"COT24": "reasoning", "COT128": "reasoning", "REWRITE": "plain wording"}
SHAM_SEED = 4100
REPLY_LINE = "Reply with only the letter of the category."


# ------------------------------------------------------------------ prompts (frozen wording)
def cot_head(classes, text):
    return ("Think about which category this bank transaction belongs to.\n\n"
            f"Categories: {', '.join(classes)}\n\nDescription: {text}\n\n")


def cot24_prompt(classes, text):
    return cot_head(classes, text) + "Give your reasoning in one short phrase. Reply with the phrase only."


def cot128_prompt(classes, text):
    return cot_head(classes, text) + ("Reason step by step in at most three short sentences. "
                                      "Reply with the reasoning only.")


def rewrite_prompt(text):
    return ("Rewrite this bank transaction description as plain, readable words. Expand "
            "abbreviations but do not add any other information. Reply with the rewritten "
            f"description only.\n\nDescription: {text}")


def review_prompt(classes, text, first):
    base = label_prompt(classes, text, 0, 0)
    assert base.endswith(REPLY_LINE)
    add = (f"A first pass chose: {LETTERS[first]}. {classes[first]}\n"
           "Check whether this is correct and choose the best category.\n\n")
    return base[:-len(REPLY_LINE)] + add + REPLY_LINE


def one_line(s):
    return s.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def augmented(method, text, output):
    """Second-call description; an empty output leaves the text unchanged (as with_note)."""
    out = one_line(output)
    if method in ("NOTE", "SHAM"):
        return with_note(text, out)
    return f"{text} ({TAGS[method]}: {out})" if out else text


def reorder_probs(llm, classes, texts):
    """Mean of the two category orders, aligned to the original order."""
    n = len(classes)
    p = llm.label_probs([label_prompt(classes, t, 0, 0) for t in texts], n)
    rev = tuple(classes[::-1])
    q = llm.label_probs([label_prompt(rev, t, 0, 0) for t in texts], n)
    return (p + q[:, ::-1]) / 2


def sham_donors(texts, groups, seed=SHAM_SEED):
    """Random permutation d with groups[d[i]] != groups[i] and texts[d[i]] != texts[i];
    violating positions are repaired by random swaps drawn from the same generator."""
    rng = np.random.default_rng(seed)
    n = len(texts)
    d = rng.permutation(n)

    def ok(i, j):
        return groups[j] != groups[i] and texts[j] != texts[i]

    for i in range(n):
        if ok(i, d[i]):
            continue
        for k in rng.permutation(n):
            if ok(i, d[k]) and ok(k, d[i]):
                d[i], d[k] = d[k], d[i]
                break
        else:
            raise ValueError("no valid donor permutation")
    assert all(ok(i, d[i]) for i in range(n))
    return d


# ------------------------------------------------------------------ LLM calls
def gen128(llm, prompts):
    """LLM.notes with 128 new tokens; separate cache kind."""
    def compute(batch):
        import torch
        with torch.inference_mode():
            inp = llm._encode(batch)
            out = llm.model.generate(**inp, max_new_tokens=128, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=llm.tok.pad_token_id)
        texts = llm.tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return [t.strip() for t in texts]
    return llm._run("note:128", list(prompts), compute)


def log(msg):
    OUT.mkdir(exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


def wait_for_gpu(need_mib=10000):
    """Wait (never stop other programs) until the card has room for the model."""
    while True:
        free = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True).split()[0])
        if free >= need_mib:
            return
        log(f"waiting for GPU: {free} MiB free")
        time.sleep(120)


def guarded(llm, fn, kind, prompts, *args):
    """Run an LLM call; log cache hits; halve the batch on out-of-memory."""
    keys = {llm._key(kind, p) for p in prompts}
    hits = len(llm.cache.get(sorted(keys)))
    log(f"  {kind}: {len(prompts)} prompts, {len(keys)} unique, {hits} cached")
    if hits < len(keys) and llm.model is None:
        wait_for_gpu()
    while True:
        try:
            return fn(prompts, *args)
        except Exception as e:
            if "out of memory" not in str(e).lower() or llm.batch_size <= 1:
                raise
            import torch
            llm.batch_size //= 2
            torch.cuda.empty_cache()
            log(f"  out of memory, batch size now {llm.batch_size}")


class Runner:
    def __init__(self, llm, classes, texts, groups):
        self.llm, self.classes = llm, tuple(classes)
        self.texts, self.groups = [str(t) for t in texts], [str(g) for g in groups]
        self.C = len(self.classes)

    def label(self, prompts):
        return guarded(self.llm, self.llm.label_probs, f"label:{self.C}", prompts, self.C)

    def classify(self, descriptions):
        return self.label([label_prompt(self.classes, t, 0, 0) for t in descriptions])

    def generate(self, method):
        c, t = self.classes, self.texts
        if method == "NOTE":
            return guarded(self.llm, self.llm.notes, "note", [note_prompt(x) for x in t])
        if method == "COT24":
            return guarded(self.llm, self.llm.notes, "note", [cot24_prompt(c, x) for x in t])
        if method == "REWRITE":
            return guarded(self.llm, self.llm.notes, "note", [rewrite_prompt(x) for x in t])
        assert method == "COT128"
        return guarded(self.llm, lambda p: gen128(self.llm, p), "note:128",
                       [cot128_prompt(c, x) for x in t])

    def run(self, method):
        """-> dict(probs=..., [generated=...], [donor=...])."""
        t, extra = self.texts, {}
        if method == "ZERO":
            probs = self.classify(t)
        elif method == "REVIEW":
            first = self.classify(t).argmax(1)
            probs = self.label([review_prompt(self.classes, x, int(k)) for x, k in zip(t, first)])
        elif method == "REORDER":
            self.classify(t)    # cache hits; logged
            rev = self.classes[::-1]
            self.label([label_prompt(rev, x, 0, 0) for x in t])
            probs = reorder_probs(self.llm, self.classes, t)
        else:
            if method == "SHAM":
                donor = sham_donors(t, self.groups)
                notes = self.generate("NOTE")
                out = [notes[j] for j in donor]
                extra["donor"] = donor
            else:
                out = self.generate(method)
            probs = self.classify([augmented(method, x, o) for x, o in zip(t, out)])
            extra["generated"] = np.array(out, dtype=str)
        return dict(probs=probs, pred=probs.argmax(1), **extra)


def load_inputs(name):
    """Class names, texts and groups of a table; labels are not passed on."""
    from src import data as D
    table = D.load_table(name)
    classes = tuple(sorted(table["label"].unique()))
    assert len(classes) == 16
    return classes, table["text"].astype(str).tolist(), table["group"].astype(str).tolist()


def check_sha():
    import round3
    want = (ROOT / "results_v4" / "code_sha.txt").read_text(encoding="utf8")
    got = round3.code_sha()
    assert got == want, f"source hash changed: {got} != {want}"
    return got


# ------------------------------------------------------------------ format check
def smoke():
    import torch
    classes, texts, groups = load_inputs("lt_dev")
    r = Runner(LLM("qwen3"), classes, texts[:60], groups[:60])
    lines = ["Format check on lt_dev[:60]. No scores are computed.", ""]
    res = {m: r.run(m) for m in METHODS}
    llm = r.llm
    llm._load()
    for m in METHODS:
        out = res[m]
        p = out["probs"]
        assert p.shape == (60, 16) and np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-3)
        lines.append(f"== {m}: probs shape {p.shape}, rows sum to 1")
        if "generated" in out:
            gen = list(out["generated"])
            limit = 128 if m == "COT128" else 24
            n_tok = [len(llm.tok.encode(g, add_special_tokens=False)) for g in gen]
            lines.append(f"empty {sum(not g for g in gen)}/60, at token limit "
                         f"{sum(n >= limit for n in n_tok)}/60, with newline "
                         f"{sum(chr(10) in g for g in gen)}/60")
            for i in (0, 15, 30, 45, 59):
                lines.append(f"  [{i}] {r.texts[i]!r} -> {str(gen[i])!r}")
        lines.append("")
    # prefix split of REVIEW prompts: same tokens and same probabilities as a full forward
    first = res["ZERO"]["pred"]
    prompts = [review_prompt(classes, r.texts[i], int(first[i])) for i in (0, 20, 40)]
    ids = [llm.tok.encode(x, add_special_tokens=False) for x in LETTERS[:16]]
    ids = [x[0] for x in ids]
    for p, i in zip(prompts, (0, 20, 40)):
        chat = llm._chat(p)
        head = chat[:chat.index("\n\n", chat.index("\nCategories:\n"))]
        enc = lambda s: llm.tok.encode(s, add_special_tokens=False)
        assert enc(head) + enc(chat[len(head):]) == enc(chat), "prefix split changes tokens"
        assert "A first pass chose" not in head and "A first pass chose" in chat[len(head):]
        with torch.inference_mode():
            x = torch.tensor([enc(chat)], device="cuda")
            full = torch.softmax(llm.model(input_ids=x, logits_to_keep=1).logits[0, -1, ids].float(), -1)
        diff = float(np.abs(full.cpu().numpy() - res["REVIEW"]["probs"][i]).max())
        lines.append(f"REVIEW prefix check row {i}: tokens identical, max |p_cached - p_full| = {diff:.4f}")
    lines += ["", "REVIEW second-call prompt, row 0:", prompts[0], "",
              "COT24 prompt, row 0:", cot24_prompt(classes, r.texts[0]), "",
              "REWRITE prompt, row 0:", rewrite_prompt(r.texts[0])]
    (OUT / "smoke.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    log("smoke done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sha = check_sha()
    log(f"start {'smoke' if args.smoke else 'full'} run, src sha {sha}, pid {os.getpid()}")
    if args.smoke:
        smoke()
    else:
        (OUT / "preds").mkdir(exist_ok=True)
        llm = LLM("qwen3")
        for name in TABLES:
            r = Runner(llm, *load_inputs(name))
            for m in METHODS:
                path = OUT / "preds" / f"{name}_{m}.npz"
                if path.exists():
                    log(f"{name} {m}: exists, skipped")
                    continue
                log(f"{name} {m}: start ({len(r.texts)} rows)")
                t0 = time.time()
                out = r.run(m)
                tmp = path.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    np.savez_compressed(f, **out)
                os.replace(tmp, path)
                log(f"{name} {m}: done in {time.time() - t0:.0f} s")
        log(f"newly generated this process: {llm.generated}")
    check_sha()
    log("ALL DONE")


if __name__ == "__main__":
    main()
