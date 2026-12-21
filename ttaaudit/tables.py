"""Tier 1: audit a published per-(method, domain) results table.

The claim under test is "harder domains benefit more". Two artefacts make a
pooled correlation unreliable: method identity acts as a lurking variable, and
domains are reused across methods. This module reports the pooled and the
within-method Spearman correlation, the squared-association drop, and a
method-fixed-effects slope with domain-clustered standard errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _zscore_within(df, method, value):
    out = df.copy()
    out["_z"] = out.groupby(method)[value].transform(
        lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0.0)
    return out


def _bootstrap_rho(x, y, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(len(x), len(x), replace=True)
        if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
            continue
        vals.append(spearmanr(x[idx], y[idx])[0])
    if not vals:
        return (float("nan"), float("nan"))
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))


def _fe_slope(df, method, domain, zs, gain):
    """delta ~ zs + method dummies, with domain-clustered standard errors.

    Method fixed effects are the control the paper uses; domain enters only as
    the clustering unit, not as a regressor.
    """
    d = df[[method, domain, zs, gain]].dropna().copy()
    domains, methods = sorted(d[domain].unique()), sorted(d[method].unique())
    X = [np.ones(len(d)), d[zs].to_numpy(float)]
    for m in methods[1:]:
        X.append((d[method] == m).to_numpy(float))
    X = np.column_stack(X)
    y = d[gain].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in domains:
        m = (d[domain] == g).to_numpy()
        score = X[m].T @ resid[m]
        meat += np.outer(score, score)
    cov = xtx_inv @ meat @ xtx_inv
    G, n, k = len(domains), len(d), X.shape[1]
    if G > 1:
        cov *= (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0))), len(d)


def audit_table(df, method="method", domain="domain", zs="zs", gain="gain",
                n_boot=2000, seed=2026, insample=None, heldout=None):
    """Return the pooled/within audit of one results table as a dict."""
    need = [method, domain, zs, gain]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError("missing columns: %s" % ", ".join(missing))
    d = df.copy()
    for col in (zs, gain):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=need)
    if len(d) < 3:
        raise ValueError("fewer than three usable rows after dropping missing values")

    rho_p, p_p = spearmanr(d[zs], d[gain])
    dz = _zscore_within(d, method, gain)
    rho_w, p_w = spearmanr(dz[zs], dz["_z"])
    lo_p, hi_p = _bootstrap_rho(d[zs], d[gain], n_boot, seed)
    lo_w, hi_w = _bootstrap_rho(dz[zs], dz["_z"], n_boot, seed)
    beta, se, n_fe = _fe_slope(d, method, domain, zs, gain)

    per = []
    for m, g in d.groupby(method):
        if len(g) < 5 or g[zs].nunique() < 2:
            continue
        r, pv = spearmanr(g[zs], g[gain])
        per.append({"method": str(m), "n": int(len(g)), "rho": float(r), "p": float(pv)})

    out = {
        "n_pairs": int(len(d)),
        "n_methods": int(d[method].nunique()),
        "n_domains": int(d[domain].nunique()),
        "pooled_rho": float(rho_p), "pooled_p": float(p_p),
        "pooled_ci95": [lo_p, hi_p],
        "within_method_rho": float(rho_w), "within_p": float(p_w),
        "within_ci95": [lo_w, hi_w],
        "rho2_drop": (float(1 - (rho_w ** 2) / (rho_p ** 2))
                      if abs(rho_p) >= 0.05 else None),
        "fe_slope": beta, "fe_slope_se": se, "fe_n": n_fe,
        "per_method": per,
    }
    if insample and heldout and insample in d.columns and heldout in d.columns:
        x = pd.to_numeric(d[insample], errors="coerce").to_numpy(float)
        y = pd.to_numeric(d[heldout], errors="coerce").to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 3:
            out["inflation_ratio_median"] = (
                float(np.median(x[ok] / y[ok])) if np.all(y[ok] != 0) else None)
            out["inflation_gap_median"] = float(np.median(np.abs(x[ok] - y[ok])))
    return out


def mp_screen(in_sample, n_per_class, dim):
    """Order-of-magnitude screen for an in-sample class-specific oracle gain.

    The noise edge of a sample covariance fitted on ``n_per_class`` samples in
    ``dim`` dimensions gives the factor ``(1 + sqrt(dim / n_per_class))**2``.
    Dividing the in-sample gain by it says whether the reading is even the
    right order of magnitude.

    It is a screen, not a correction. Across the ten natural domains of the
    paper ``(in sample / held out) / factor`` spans 0.19 to 3.96, so no single
    calibration constant exists; the screened value stays between 0.19 and 3.96
    times the measured one, which is enough to flag an implausible oracle and
    not enough to replace a split-half measurement.
    """
    n_per_class, dim = float(n_per_class), float(dim)
    if n_per_class <= 0 or dim <= 0:
        raise ValueError("n_per_class and dim must be positive")
    factor = (1.0 + np.sqrt(dim / n_per_class)) ** 2
    return {"factor": float(factor),
            "implied_heldout": float(in_sample) / factor,
            "screen_only": True,
            "reported_ratio_range": (0.19, 3.96)}


def checklist(report):
    """Reporting-completeness lines, each tied to a number in the report."""
    r = report
    gap = r.get("inflation_gap_median")
    lines = [
        ("pooled and within-method correlation both reported", True,
         "pooled %+.3f -> within %+.3f" % (r["pooled_rho"], r["within_method_rho"])),
        ("method-fixed-effects slope reported", np.isfinite(r["fe_slope_se"]),
         "FE %+.3f (SE %.3f, n=%d)" % (r["fe_slope"], r["fe_slope_se"], r["fe_n"])),
        ("at least two methods with n>=5", len(r["per_method"]) >= 2,
         "%d methods with n>=5" % len(r["per_method"])),
        ("oracle gain supplied as a held-out/in-sample pair", gap is not None,
         ("in-sample minus held-out, median %.2f pp" % gap
          if gap is not None else "no oracle columns supplied")),
    ]
    return [{"item": a, "status": "ok" if b else "warn", "value": c} for a, b, c in lines]
