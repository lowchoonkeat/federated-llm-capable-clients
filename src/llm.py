"""Local LLM: letter-code classification (single forward pass) and Auto-Note.
All results are cached on disk by (model, prompt hash)."""
import copy
import hashlib
import os
import pickle
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODELS = {"qwen3": "Qwen/Qwen3-4B", "qwen25": "Qwen/Qwen2.5-1.5B-Instruct"}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# One generic sentence per class name; no dataset examples.
CLASS_HELP = {
    # D1
    "Amazon": "purchases from Amazon",
    "Bills": "recurring household or service bills",
    "Cash": "cash withdrawals or cash handling",
    "Clothes": "clothing and footwear",
    "Dine Out": "restaurants, cafes, bars and takeaway food",
    "Entertainment": "leisure, media, events and hobbies",
    "Fitness": "gyms, sport and exercise",
    "Groceries": "food and household supplies from shops",
    "Home Improvement": "home repair, furnishing and improvement",
    "Hotels": "hotel and other accommodation stays",
    "Insurance": "insurance premiums",
    "Interest": "interest paid or charged by a bank",
    "Investment": "money put into investment or trading products",
    "Mortgage": "mortgage repayments",
    "Other Shopping": "retail purchases not covered by another category",
    "Others": "bank fees and other items that fit no other category",
    "Paycheck": "salary or wages from an employer",
    "Savings": "transfers into savings",
    "Services": "payments to people or businesses for services",
    "Supplementary Income": "money received outside the main salary",
    "Travel": "transport and trips",
}


def class_help(name):
    if name in CLASS_HELP:
        return CLASS_HELP[name]
    return "transactions related to " + name.replace("_", " ").lower()


def money(amount, direction):
    if direction == 0:
        return ""
    return f"\nDirection: {'money in' if direction > 0 else 'money out'}\nAmount: {amount:.2f}"


def label_prompt(classes, text, amount, direction, examples=()):
    """examples: iterable of (text, amount, direction, class_index)."""
    options = "\n".join(f"{LETTERS[i]}. {c}: {class_help(c)}" for i, c in enumerate(classes))
    s = ("Classify the bank transaction into exactly one category.\n\nCategories:\n"
         f"{options}\n")
    if examples:
        s += "\nExamples:\n" + "\n".join(
            f"Transaction: {t}{money(a, d)}\nAnswer: {LETTERS[c]}\n" for t, a, d, c in examples)
    s += (f"\nTransaction: {text}{money(amount, direction)}\n\n"
          "Reply with only the letter of the category.")
    return s


def note_prompt(text):
    return ("In one short phrase, say what kind of merchant or payee appears in this bank "
            "transaction description and what a payment to it is typically for. "
            f"Reply with the phrase only.\n\nDescription: {text}")


class Cache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v BLOB)")

    def get(self, keys):
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = "SELECT k, v FROM c WHERE k IN (%s)" % ",".join("?" * len(chunk))
            out.update({k: pickle.loads(v) for k, v in self.db.execute(q, chunk)})
        return out

    def put(self, items):
        self.db.executemany("INSERT OR REPLACE INTO c VALUES (?, ?)",
                            [(k, pickle.dumps(v)) for k, v in items])
        self.db.commit()


class LLM:
    def __init__(self, key="qwen3", batch_size=24, cache_path=None):
        self.key, self.name = key, MODELS[key]
        self.batch_size = batch_size
        self.cache = Cache(cache_path or ROOT / "data" / "llm_cache.sqlite")
        self.model = self.tok = None
        self._prefix = {}
        self.generated = {"label": 0, "note": 0}

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.float16).to("cuda").eval()

    def _chat(self, prompt):
        kw = {"enable_thinking": False} if self.key == "qwen3" else {}
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True, **kw)

    def _key(self, kind, prompt):
        return hashlib.sha256(f"{self.name}\x00{kind}\x00{prompt}".encode()).hexdigest()

    def _run(self, kind, prompts, compute):
        keys = [self._key(kind, p) for p in prompts]
        have = self.cache.get(sorted(set(keys)))
        todo = {k: p for k, p in zip(keys, prompts) if k not in have}
        if todo:
            self._load()
            # sort by length: less padding
            items = sorted(todo.items(), key=lambda kv: len(kv[1]))
            for i in range(0, len(items), self.batch_size):
                chunk = items[i:i + self.batch_size]
                values = compute([p for _, p in chunk])
                self.cache.put([(k, v) for (k, _), v in zip(chunk, values)])
                have.update({k: v for (k, _), v in zip(chunk, values)})
                self.generated[kind.split(":")[0]] += len(chunk)
            import torch
            if torch.cuda.is_available():   # keep VRAM headroom for the next batch / SLM
                torch.cuda.empty_cache()
        return [have[k] for k in keys]

    def _encode(self, prompts):
        return self.tok([self._chat(p) for p in prompts], return_tensors="pt", padding=True,
                        add_special_tokens=False).to("cuda")

    def _next_logits(self, prompts):
        """Next-token logits. The shared head of each prompt (instruction + category
        list) is encoded once and its KV cache reused; suffixes are left padded."""
        import torch
        chats = [self._chat(p) for p in prompts]
        heads = [c[:c.index("\n\n", c.index("\nCategories:\n"))] for c in chats]
        out = torch.empty((len(prompts), self.model.config.vocab_size), device="cuda")
        for head in dict.fromkeys(heads):
            rows = [i for i, h in enumerate(heads) if h == head]
            if head not in self._prefix:
                ids = self.tok([head], return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
                cache = self.model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
                self._prefix[head] = (ids.shape[1], cache)
            n_head, cache = self._prefix[head]
            cache = copy.deepcopy(cache)
            cache.batch_repeat_interleave(len(rows))
            inp = self.tok([chats[i][len(head):] for i in rows], return_tensors="pt",
                           padding=True, add_special_tokens=False).to("cuda")
            mask = torch.cat([torch.ones((len(rows), n_head), dtype=inp.attention_mask.dtype,
                                         device="cuda"), inp.attention_mask], dim=1)
            position = (n_head + inp.attention_mask.cumsum(1) - 1).clamp_min(0)
            out_rows = self.model(input_ids=inp.input_ids, attention_mask=mask, position_ids=position,
                                  cache=cache, use_cache=True, logits_to_keep=1)
            out = out.to(out_rows.logits.dtype)
            out[rows] = out_rows.logits[:, -1, :]
        return out

    def label_probs(self, prompts, n_classes):
        """Softmax over the class-letter logits of the next token. Returns (n, n_classes)."""
        def compute(batch):
            import torch
            ids = []
            for letter in LETTERS[:n_classes]:
                enc = self.tok.encode(letter, add_special_tokens=False)
                assert len(enc) == 1, f"code {letter} is not a single token"
                ids.append(enc[0])
            with torch.inference_mode():
                logits = self._next_logits(batch)
                return list(torch.softmax(logits[:, ids].float(), dim=-1).cpu().numpy())
        if not prompts:
            return np.zeros((0, n_classes), dtype=np.float32)
        return np.stack(self._run(f"label:{n_classes}", prompts, compute))

    def notes(self, prompts):
        def compute(batch):
            import torch
            with torch.inference_mode():
                inp = self._encode(batch)
                out = self.model.generate(**inp, max_new_tokens=24, do_sample=False,
                                          temperature=None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            return [t.strip() for t in texts]
        return self._run("note", list(prompts), compute)

    def unload(self):
        if self.model is not None:
            import torch
            self.model = None
            torch.cuda.empty_cache()


class Encoder:
    """Frozen MiniLM sentence encoder with an on-disk cache."""
    name = "sentence-transformers/all-MiniLM-L6-v2"
    dim = 384

    def __init__(self, cache_path=None, device=None):
        self.cache = Cache(cache_path or ROOT / "data" / "emb_cache.sqlite")
        self.mem, self.model, self.device = {}, None, device

    def __call__(self, texts):
        texts = [str(t) for t in texts]
        missing = sorted({t for t in texts if t not in self.mem})
        if missing:
            self.mem.update(self.cache.get(missing))
            missing = [t for t in missing if t not in self.mem]
        if missing:
            if self.model is None:
                import torch
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(
                    self.name, device=self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            vec = self.model.encode(missing, batch_size=128, normalize_embeddings=True,
                                    show_progress_bar=False).astype(np.float32)
            self.cache.put(list(zip(missing, vec)))
            self.mem.update(zip(missing, vec))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.mem[t] for t in texts])
