"""Tier 2: the split-half held-out audit on cached features.

The protocol is the one in the paper, Section 2: fit the whitening, the class
centres and the class-specific deviation with labels on one half of a domain,
score the other half, and compare against fitting and scoring on the same
samples. Nothing here is specific to CLIP beyond the input format.

Input: ``features`` [N, d], integer ``labels`` [N], ``protos`` [C, d].
"""
from __future__ import annotations

import numpy as np

try:                                    # optional; a diagonal-shrinkage fallback is used
    from sklearn.covariance import LedoitWolf
except Exception:                       # pragma: no cover
    LedoitWolf = None


def _unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _zs_scores(features, protos):
    return _unit(features) @ _unit(protos).T


def _pooled_cov(z, masks, ids):
    d = z.shape[1]
    cov = np.zeros((d, d), dtype=np.float64)
    total = 0
    for c in ids:
        m = masks[c]
        if not m.any():
            continue
        x = z[m] - z[m].mean(axis=0)
        cov += x.T @ x
        total += int(m.sum())
    if total:
        cov /= total
    return cov


def _sym_sqrt_inv(cov, eig_tol=1e-6):
    ev, v = np.linalg.eigh((cov + cov.T) / 2)
    lo = float(max(eig_tol, 1e-3 * ev.max()))
    ev = np.clip(ev, lo, None)
    return (v * np.sqrt(1.0 / ev)) @ v.T


def _shrink_cov(xc):
    """Ledoit-Wolf covariance of centred rows; diagonal fallback without sklearn."""
    if LedoitWolf is not None:
        lw = LedoitWolf(assume_centered=True, block_size=200).fit(xc)
        return np.asarray(lw.covariance_, dtype=np.float64)
    n, d = xc.shape
    s = (xc.T @ xc) / max(n - 1, 1)
    lam = min(1.0, d / max(n, 1))
    return (1 - lam) * s + lam * np.eye(d) * np.trace(s) / d


def _class_delta(z, masks, ids, n_c):
    """Delta_c = Sigma_c - I, zero-sum corrected; all in the whitened space."""
    d = z.shape[1]
    ident = np.eye(d)
    raw = {}
    for c in ids:
        m = masks[c]
        if int(m.sum()) < 2:
            raw[c] = np.zeros_like(ident)
            continue
        xc = z[m] - z[m].mean(axis=0)
        raw[c] = _shrink_cov(xc) - ident
    tot = float(sum(n_c.get(c, 0) for c in ids))
    mean = np.zeros_like(ident)
    for c in ids:
        if tot > 0:
            mean = mean + (float(n_c.get(c, 0)) / tot) * raw[c]
    return {c: raw[c] - mean for c in ids}


def _eig(deltas, ids):
    w = np.empty((len(ids), deltas[ids[0]].shape[0]))
    v = np.empty((len(ids),) + deltas[ids[0]].shape)
    for j, c in enumerate(ids):
        dd = (deltas[c] + deltas[c].T) / 2.0
        w[j], v[j] = np.linalg.eigh(dd)
    return w, v


def _scores(z, centers, w, v, alpha, chunk=2048):
    """Mahalanobis score + logdet for (I + alpha * Delta_c)^-1, one class at a time."""
    ev = np.clip(1.0 + alpha * w, 1e-6, None)          # [C, d]
    ld = np.log(ev).sum(axis=1)                        # [C]
    out = np.empty((len(z), len(centers)), dtype=np.float64)
    for j in range(len(centers)):
        inv = (v[j] * (1.0 / ev[j])[None, :]) @ v[j].T
        for s in range(0, len(z), chunk):
            zc = z[s:s + chunk] - centers[j]
            t = zc @ inv
            out[s:s + chunk, j] = np.einsum("nd,nd->n", t, zc) + ld[j]
    return out


def _fit(z_fit, y_fit, ids):
    masks = {c: (y_fit == c) for c in ids}
    n_c = {c: int(masks[c].sum()) for c in ids}
    a = _sym_sqrt_inv(_pooled_cov(z_fit, masks, ids))
    zw = z_fit @ a
    centers = np.stack([zw[masks[c]].mean(axis=0) if masks[c].any()
                        else np.zeros(zw.shape[1]) for c in ids])
    deltas = _class_delta(zw, masks, ids, n_c)
    return a, centers, deltas


def split_half_audit(features, labels, protos, seeds=(1, 2, 3, 4, 5),
                     q=0.5, alphas=None, pseudo_labels=False):
    """Run the audit on one domain.

    Returns per-seed rows plus the domain summary. ``cs_*`` values are in
    accuracy points; the caller divides by 100 if it wants fractions.

    The held-out arm fits whitening, centres and the class-specific deviation
    on one half and scores the other. The in-sample arm refits on every sample
    it scores: the whole domain under true labels (seed-independent), or the
    pseudo-labelled fit half when ``pseudo_labels`` is set.
    """
    if not 0.0 < float(q) <= 1.0:
        raise ValueError("q must be in (0, 1]")
    f = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    p = np.asarray(protos, dtype=np.float64)
    seeds = list(seeds)
    n, d = f.shape
    if n < 2 * int(p.shape[0]):
        raise ValueError("fewer than two samples per class on average")
    classes = int(p.shape[0])
    ids = list(range(classes))
    alphas = list(alphas) if alphas is not None else [round(0.1 * i, 1) for i in range(11)]

    # In-sample control. With true labels the paper's oracle refits the
    # statistics on the whole domain and scores the same domain, so this arm
    # does not depend on the split seed; with pseudo-labels the deployable
    # reading is the pseudo-labelled fit half scored against its true labels.
    acc_is_fixed = None
    if not pseudo_labels:
        a_i, centers_i, deltas_i = _fit(f, y, ids)
        w_i, v_i = _eig(deltas_i, ids)
        z_is_fixed = f @ a_i
        acc_is_fixed = {al: float((_scores(z_is_fixed, centers_i, w_i, v_i, al)
                                   .argmin(axis=1) == y).mean())
                        for al in alphas}

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        h = n // 2
        fi, ti = perm[:h], perm[h:]

        if pseudo_labels:
            s = _zs_scores(f[fi], p)
            y_fit = s.argmax(axis=1)
            if q >= 1.0:
                keep = np.ones(len(fi), dtype=bool)
            else:
                k = max(int(round(q * len(fi))), 1)
                keep = s.max(axis=1) >= np.sort(s.max(axis=1))[::-1][k - 1]
            fi, y_fit = fi[keep], y_fit[keep]
        else:
            y_fit = y[fi]

        a, centers, deltas = _fit(f[fi], y_fit, ids)
        w, v = _eig(deltas, ids)
        z_ho = f[ti] @ a

        acc = {"ho": {al: float((_scores(z_ho, centers, w, v, al).argmin(axis=1)
                                 == y[ti]).mean()) for al in alphas}}
        if pseudo_labels:
            z_is = f[fi] @ a
            acc["is"] = {al: float((_scores(z_is, centers, w, v, al).argmin(axis=1)
                                    == y[fi]).mean()) for al in alphas}
        else:
            acc["is"] = acc_is_fixed
        best_ho = max(acc["ho"], key=acc["ho"].get)
        best_is = max(acc["is"], key=acc["is"].get)
        rows.append({
            "seed": int(seed),
            "n_fit": int(len(fi)),
            "zs": float((_zs_scores(f[ti], p).argmax(axis=1) == y[ti]).mean()),
            "a0_ho": acc["ho"][0.0],
            "a0_is": acc["is"][0.0],
            "best_alpha_ho": best_ho,
            "best_alpha_is": best_is,
            "cs_ho": acc["ho"][best_ho] - acc["ho"][0.0],
            "cs_is": acc["is"][best_is] - acc["is"][0.0],
            "cs_ho_fixed": acc["ho"][0.1] - acc["ho"][0.0],
            "cs_is_fixed": acc["is"][0.1] - acc["is"][0.0],
        })

    keys = ["zs", "a0_ho", "a0_is", "cs_ho", "cs_is", "cs_ho_fixed", "cs_is_fixed"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary["inflation"] = (summary["cs_is"] / summary["cs_ho"]
                            if abs(summary["cs_ho"]) > 1e-12 else float("nan"))
    return {"per_seed": rows, "summary": summary,
            "settings": {"seeds": len(seeds), "q": q,
                         "pseudo_labels": bool(pseudo_labels)}}
