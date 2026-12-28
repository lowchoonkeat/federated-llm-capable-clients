"""Oracle holds the ground truth. Method code never receives an Oracle's labels
except through the two explicit methods used by SUP and the Dirichlet partition."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


class Oracle:
    def __init__(self, y_train, y_test, test_groups):
        self.__y_train = np.asarray(y_train, dtype=np.int64).copy()
        self.__y_test = np.asarray(y_test, dtype=np.int64).copy()
        groups = np.asarray(test_groups)
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        # each unique (normalised) description carries total weight 1
        self.__desc_weight = 1.0 / counts[inverse]

    # ---- explicit, disclosed uses of labels --------------------------------
    def train_labels_for_sup(self):
        return self.__y_train.copy()

    def dirichlet_partition(self, n_clients, alpha, seed, min_size=5):
        """Label-skewed client split (simulation only). Returns a list of index arrays."""
        y = self.__y_train
        rng = np.random.default_rng(seed)
        classes = np.unique(y)
        for _ in range(100):
            parts = [[] for _ in range(n_clients)]
            for c in classes:
                idx = rng.permutation(np.flatnonzero(y == c))
                props = rng.dirichlet([alpha] * n_clients)
                cuts = (np.cumsum(props)[:-1] * len(idx)).astype(int)
                for k, chunk in enumerate(np.split(idx, cuts)):
                    parts[k].extend(chunk.tolist())
            if min(map(len, parts)) >= min_size:
                break
        else:  # top up small clients from the largest one
            while min(map(len, parts)) < min_size:
                small = int(np.argmin([len(p) for p in parts]))
                large = int(np.argmax([len(p) for p in parts]))
                parts[small].append(parts[large].pop(int(rng.integers(len(parts[large])))))
        return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]

    # ---- scoring -------------------------------------------------------------
    def score(self, pred, probs=None, n_bins=15):
        y, pred = self.__y_test, np.asarray(pred)
        present = np.unique(y)
        w = self.__desc_weight
        out = {
            "macro_f1": f1_score(y, pred, labels=present, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "desc_macro_f1": f1_score(y, pred, labels=present, average="macro",
                                      sample_weight=w, zero_division=0),
            "desc_accuracy": accuracy_score(y, pred, sample_weight=w),
        }
        if probs is not None:
            conf = np.asarray(probs).max(axis=1)
            correct = (pred == y).astype(float)
            bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
            out["ece"] = float(sum(
                abs(correct[bins == b].sum() - conf[bins == b].sum()) for b in range(n_bins)
            ) / len(y))
        return out

    def net_corrections(self, before, after, mask):
        """(wrong->right) minus (right->wrong) among triggered test samples."""
        y = self.__y_test
        m = np.asarray(mask, dtype=bool)
        return int((np.asarray(after)[m] == y[m]).sum() - (np.asarray(before)[m] == y[m]).sum())

    def train_net_corrections(self, before, after, index):
        y = self.__y_train[np.asarray(index, dtype=np.int64)]
        return int((np.asarray(after) == y).sum() - (np.asarray(before) == y).sum())
