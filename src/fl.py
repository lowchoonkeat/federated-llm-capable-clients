"""Small model, local (robust) training, FedAvg / FedProx, GMM split, bounded weighting."""
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

EMB = 384
IN_DIM = EMB * 2 + 3            # description, note, has_note, log amount, direction
HAS_NOTE = EMB * 2


def make_model(n_classes, seed, device="cpu"):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(IN_DIM, 256), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(256, n_classes)).to(device)


def build_features(desc_emb, amount, direction):
    x = np.zeros((len(desc_emb), IN_DIM), dtype=np.float32)
    x[:, :EMB] = desc_emb
    x[:, HAS_NOTE + 1] = np.log1p(np.asarray(amount, dtype=np.float64))
    x[:, HAS_NOTE + 2] = np.asarray(direction, dtype=np.float32)
    return x


def set_notes(x, index, note_emb):
    x[index, EMB:HAS_NOTE] = note_emb
    x[index, HAS_NOTE] = 1.0


@torch.inference_mode()
def predict_proba(model, x):
    model.eval()
    return torch.softmax(model(x), dim=1)


def entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def norm_entropy(p):
    return entropy(p) / np.log(max(p.shape[1], 2))


def margin(p):
    if p.shape[1] < 2:
        return np.ones(len(p))
    top = np.sort(p, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def prior_adjust(p, floor=1e-6):
    """Divide class probabilities (n, C) by their mean over these n samples (one
    client's local data), then renormalise rows. Works on numpy and torch."""
    a = p / p.mean(0).clip(min=floor)
    return a / a.sum(1)[:, None]


def gmm_clean_mask(losses, seed, min_n=10, threshold=0.5):
    """Small-loss split with a two-component GMM; small clients are all clean."""
    losses = np.asarray(losses, dtype=np.float64)
    span = losses.max() - losses.min() if len(losses) else 0.0
    if len(losses) < min_n or span < 1e-8:
        return np.ones(len(losses), dtype=bool)
    z = ((losses - losses.min()) / span).reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gmm = GaussianMixture(2, max_iter=100, reg_covar=5e-4, random_state=seed).fit(z)
    p_clean = gmm.predict_proba(z)[:, int(np.argmin(gmm.means_.ravel()))]
    return p_clean >= threshold


def local_train(model, x, y, *, seed, epochs=2, batch=32, lr=1e-3, clean=None,
                global_probs=None, mu=0.0, note_dropout=0.5, noise_std=0.02, noisy_kl=0.5, la=0.0):
    """Train `model` in place. `clean` (bool tensor) switches on robust training.
    la > 0: the cross-entropy uses logits + la * log(prior), prior = add-one smoothed class
    frequencies of `y` (logit adjustment); the KL term and prediction are unchanged."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = x.device
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    any_note = bool((x[:, HAS_NOTE] > 0).any())
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=gen).to(device)
        for start in range(0, len(x), batch):
            b = order[start:start + batch]
            xb = x[b]
            if any_note:
                drop = (torch.rand(len(b), generator=gen) < note_dropout).to(device)
                keep = (~drop).float()[:, None]
                xb = torch.cat([xb[:, :EMB], xb[:, EMB:HAS_NOTE + 1] * keep,
                                xb[:, HAS_NOTE + 1:]], dim=1)
            if clean is not None:
                noise = torch.randn((len(b), 2 * EMB), generator=gen).to(device) * noise_std
                noise[:, EMB:] *= xb[:, HAS_NOTE:HAS_NOTE + 1]
                xb = torch.cat([xb[:, :2 * EMB] + noise, xb[:, 2 * EMB:]], dim=1)
            logits = model(xb)
            ce_logits = logits
            if la > 0:
                prior = torch.bincount(y, minlength=logits.shape[1]).float() + 1
                ce_logits = logits + la * torch.log(prior / prior.sum())
            ce = F.cross_entropy(ce_logits, y[b], reduction="none")
            if clean is None:
                loss = ce.mean()
            else:
                kl = F.kl_div(F.log_softmax(logits, dim=1), global_probs[b],
                              reduction="none").sum(dim=1)
                loss = torch.where(clean[b], ce, noisy_kl * kl).mean()
            if anchor is not None:
                loss = loss + 0.5 * mu * sum(((p - a) ** 2).sum()
                                             for p, a in zip(model.parameters(), anchor))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def bounded_coefficients(counts, multipliers, low=0.75, high=1.25):
    """Sample-count weights times a clipped multiplier, renormalised."""
    m = np.clip(np.asarray(multipliers, dtype=np.float64), low, high)
    w = np.asarray(counts, dtype=np.float64) * m
    return w / w.sum(), m


def reliability_multipliers(counts, agreement):
    counts, r = np.asarray(counts, float), np.asarray(agreement, float)
    return 1.0 + (r - (counts * r).sum() / counts.sum())


def heuristic_multipliers(scores, gamma=0.5, neutral=0.5):
    """Method B: 1 + gamma * (H - neutral); clients without note evidence stay at 1."""
    return np.asarray([1.0 if s is None else 1.0 + gamma * (s - neutral) for s in scores])


def weighted_average(states, coefficients):
    return {k: sum(s[k] * float(c) for s, c in zip(states, coefficients)) for k in states[0]}
