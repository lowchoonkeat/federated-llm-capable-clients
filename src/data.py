"""D1 / D2 loading, normalisation, group split. Method code receives `Data`,
which contains no labels."""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .oracle import Oracle

ROOT = Path(__file__).resolve().parents[1]
D1_PATH = ROOT.parent / "code" / "dataset" / "laramee26openBankTransactionData.xlsx"
D2_DIR = ROOT / "data" / "d2"
D2_SAMPLE_SEED = 2026
N_CLIENTS = {"d1": 20, "d2": 50, "lt_dev": 20, "lt_j1": 20, "lt_j2": 20}
# long-tailed D2 variants (IMPROVEMENT.md, round 3)
LT_SPLIT_SEED = 3026                    # halves the never-used merchant groups into j1 / j2
LT_SEEDS = {"lt_dev": 3100, "lt_j1": 3101, "lt_j2": 3102}   # class ranking and row sampling
LT_DROP_CLASS = "Fees"
LT_MAX, LT_RATIO = 1000, 50
ALPHA = 0.3


@dataclass(frozen=True)
class Records:
    """Unlabelled features only."""
    text: np.ndarray        # raw description
    group: np.ndarray       # normalised description (split group)
    amount: np.ndarray      # absolute amount (0 if unavailable)
    direction: np.ndarray   # +1 credit, -1 debit, 0 unknown
    location: np.ndarray    # merchant-context proxy ('' if unavailable)
    account: np.ndarray     # account/channel proxy ('' if unavailable)

    def __len__(self):
        return len(self.text)

    def take(self, idx):
        return Records(*(getattr(self, f)[idx] for f in
                         ("text", "group", "amount", "direction", "location", "account")))


@dataclass(frozen=True)
class Data:
    name: str
    classes: tuple
    train: Records
    test: Records


def normalize(text, drop_digit_tokens=False):
    s = str(text).upper()
    if drop_digit_tokens:  # synthetic data: drop direction tag and tokens with digits
        s = re.sub(r"^\[(DEBIT|CREDIT)\]", " ", s)
        s = " ".join(t for t in re.split(r"[^A-Z0-9]+", s) if not re.search(r"\d", t))
    s = re.sub(r"[^A-Z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or str(text).upper().strip()


def clean_d1(frame):
    d = frame.copy()
    d["Category"] = d["Category"].where(d["Category"].isna(), d["Category"].astype(str).str.strip())
    d["Category"] = d["Category"].replace({
        "Services/Home Improvement": "Home Improvement", "Food Shopping": "Groceries"})
    d = d[d["Category"].notna() & (d["Category"].astype(str) != "")]
    counts = d["Category"].value_counts()
    return d[d["Category"].isin(counts[counts >= 20].index)].reset_index(drop=True)


def load_d1_table():
    d = clean_d1(pd.read_excel(D1_PATH))
    debit = d["Debit Amount"].fillna(0).to_numpy(float)
    credit = d["Credit Amount"].fillna(0).to_numpy(float)
    return pd.DataFrame({
        "text": d["Transaction Description"].astype(str).str.strip(),
        "label": d["Category"].astype(str),
        "amount": np.abs(np.where(credit != 0, credit, debit)),
        "direction": np.where(d["Credit Amount"].notna(), 1.0, -1.0),
        "location": d["Location City"].fillna("Unknown").astype(str),
        "account": d["Transaction Type"].fillna("Unknown").astype(str),
    })


def _read_d2_raw():
    files = sorted(p for p in D2_DIR.rglob("*")
                   if p.suffix in (".csv", ".parquet", ".jsonl") and ".cache" not in p.parts)
    frames = []
    for p in files:
        if p.suffix == ".csv":
            frames.append(pd.read_csv(p))
        elif p.suffix == ".parquet":
            frames.append(pd.read_parquet(p))
        else:
            frames.append(pd.read_json(p, lines=True))
    return pd.concat(frames, ignore_index=True)


def _clean_d2():
    d = _read_d2_raw()
    text_col = next(c for c in ("description", "text", "transaction_description") if c in d.columns)
    label_col = next(c for c in ("category", "label") if c in d.columns)
    t = pd.DataFrame({"text": d[text_col].astype(str).str.strip(),
                      "label": d[label_col].astype(str).str.strip()})
    return t.drop_duplicates(subset="text").sort_values(["label", "text"]).reset_index(drop=True)


def load_d2_table(per_class=300):
    t = _clean_d2()
    rng = np.random.default_rng(D2_SAMPLE_SEED)
    keep = []
    for _, g in t.groupby("label", sort=True):
        keep.extend(rng.choice(g.index.to_numpy(), size=min(per_class, len(g)), replace=False))
    t = t.loc[sorted(keep)].reset_index(drop=True)
    t["amount"], t["direction"], t["location"], t["account"] = 0.0, 0.0, "", ""
    return t


def lt_sizes(n_classes):
    """Target size of rank r = 0..n_classes-1: exponential decay with imbalance LT_RATIO."""
    return [round(LT_MAX * LT_RATIO ** (-r / (n_classes - 1))) for r in range(n_classes)]


def load_lt_table(name):
    """Long-tailed D2. lt_dev draws only from merchant groups that occur in the "d2" table;
    lt_j1 / lt_j2 each draw from their own half of the never-used groups."""
    used = set(load_table("d2")["group"])
    t = _clean_d2()
    t["group"] = [normalize(x, drop_digit_tokens=True) for x in t["text"]]
    n_labels = t.groupby("group")["label"].nunique()        # ambiguous groups, Fees included
    ambiguous = set(n_labels[n_labels > 1].index)
    t = t[(t["label"] != LT_DROP_CLASS) & ~t["group"].isin(ambiguous)].reset_index(drop=True)
    classes = sorted(t["label"].unique())
    if name == "lt_dev":
        t = t[t["group"].isin(used)]
    else:
        t = t[~t["group"].isin(used)]
        split = np.random.default_rng(LT_SPLIT_SEED)
        mine = []
        for c in classes:           # per class, half of the groups each
            g = split.permutation(np.sort(t.loc[t["label"] == c, "group"].unique()))
            mine.extend(g[:len(g) // 2] if name == "lt_j1" else g[len(g) // 2:])
        t = t[t["group"].isin(set(mine))]
    rng = np.random.default_rng(LT_SEEDS[name])
    keep = []
    for c, size in zip(rng.permutation(classes), lt_sizes(len(classes))):
        idx = t.index[t["label"] == c].to_numpy()
        keep.extend(rng.choice(idx, size=min(size, len(idx)), replace=False))
    t = t.loc[sorted(keep), ["text", "label"]].reset_index(drop=True)
    t["amount"], t["direction"], t["location"], t["account"] = 0.0, 0.0, "", ""
    return t


def group_split(groups, seed, test_frac=0.3):
    """Shuffle groups; add to test while the test share stays <= test_frac of records."""
    rng = np.random.default_rng(seed)
    uniq, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    target = int(round(test_frac * len(groups)))
    in_test = np.zeros(len(uniq), dtype=bool)
    total = 0
    for g in rng.permutation(len(uniq)):
        if total + counts[g] <= target:
            in_test[g] = True
            total += counts[g]
    mask = in_test[inverse]
    return np.flatnonzero(~mask), np.flatnonzero(mask)


_TABLE_CACHE = {}


def load_table(name):
    if name not in _TABLE_CACHE:
        if name in LT_SEEDS:
            t = load_lt_table(name)
        elif name in ("d1", "d2"):
            t = load_d1_table() if name == "d1" else load_d2_table()
        else:
            raise ValueError(name)
        t["group"] = [normalize(x, drop_digit_tokens=name != "d1") for x in t["text"]]
        _TABLE_CACHE[name] = t
    return _TABLE_CACHE[name]


def make_split(table, name, seed):
    classes = tuple(sorted(table["label"].unique()))
    y = table["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = group_split(table["group"].to_numpy().astype(str), seed)
    rec = Records(*(table[c].to_numpy() for c in
                    ("text", "group", "amount", "direction", "location", "account")))
    data = Data(name, classes, rec.take(tr), rec.take(te))
    return data, Oracle(y[tr], y[te], data.test.group.astype(str))


def load(name, seed):
    return make_split(load_table(name), name, seed)
