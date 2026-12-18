"""Tier 3: the released benchmark, checked against the numbers in the paper.

``audit_benchmark.csv`` has one row per domain with the same columns a user's
own run should produce, so the suite doubles as a schema and as a regression
test. With ``csv_path=None`` the bundled benchmark is verified against
``audit_golden.json``; with a path the user's table is summarised and the golden
comparison is skipped.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_benchmark(path=None):
    return pd.read_csv(path or os.path.join(DATA, "audit_benchmark.csv"))


def load_golden(path=None):
    with open(path or os.path.join(DATA, "audit_golden.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _mean(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.mean()) if len(s) else float("nan")


def _summarise(bench):
    nat = bench[bench["family"] == "natural"]
    cif = bench[bench["family"] == "cifar"]
    held = pd.to_numeric(nat["cs_heldout"], errors="coerce")
    cif_held = pd.to_numeric(cif["cs_heldout"], errors="coerce")
    out = {
        "n_domains": int(len(bench)),
        "n_natural": int(len(nat)),
        "n_cifar": int(len(cif)),
        "cs_heldout_mean": _mean(held),
        "cs_heldout_max": float(held.max()) if held.notna().any() else float("nan"),
        "total_heldout_mean": _mean(nat["total_heldout"]),
        "shared_gain_mean": _mean(nat["shared_gain"]),
        "cs_insample_mean": _mean(nat["cs_insample"]),
        "cs_positive_domains": int((held > 0).sum()),
        "cifar_all_negative": bool((cif_held < 0).all()) if cif_held.notna().any() else None,
    }
    out["inflation"] = (out["cs_insample_mean"] / out["cs_heldout_mean"]
                        if abs(out["cs_heldout_mean"]) > 1e-12 else float("nan"))
    return out


def _check(name, got, claim, tol):
    ok = got is not None and abs(float(got) - float(claim)) <= tol
    return {"name": name, "got": float(got) if got is not None else None,
            "expected": float(claim), "ok": bool(ok)}


def run_benchmark(csv_path=None, golden_path=None):
    """Return the benchmark summary and, for the bundled table, the golden checks."""
    bench = load_benchmark(csv_path)
    required = {"domain", "family", "cs_heldout"}
    missing = required - set(bench.columns)
    if missing:
        raise ValueError("benchmark table is missing columns: %s" % ", ".join(sorted(missing)))
    for col in ("cs_heldout", "total_heldout", "shared_gain", "cs_insample"):
        if col not in bench.columns:
            bench[col] = np.nan
    if (bench["family"] == "natural").sum() == 0:
        raise ValueError("benchmark table has no rows with family='natural'")

    summary = _summarise(bench)
    result = {"summary": summary, "checks": [], "has_golden": csv_path is None,
              "rows": bench.to_dict(orient="records")}
    if csv_path is not None:
        result["passed"] = result["failed"] = 0
        return result

    g = load_golden(golden_path)
    tol = float(g.get("tolerance", 0.02))
    checks = [
        _check("natural domains", summary["n_natural"], g["n_natural"], 0),
        _check("CIFAR partitions", summary["n_cifar"], g["n_cifar"], 0),
        _check("held-out class-specific mean (pp)", summary["cs_heldout_mean"],
               g["cs_heldout_mean"], tol),
        _check("held-out class-specific max (pp)", summary["cs_heldout_max"],
               g["cs_heldout_max"], tol),
        _check("total held-out gain mean (pp)", summary["total_heldout_mean"],
               g["total_heldout_mean"], tol),
        _check("shared first-order mean (pp)", summary["shared_gain_mean"],
               g["shared_gain_mean"], tol),
        _check("in-sample class-specific mean (pp)", summary["cs_insample_mean"],
               g["cs_insample_mean"], tol),
    ]

    board_path = os.path.join(DATA, "corruption_board.csv")
    if os.path.exists(board_path):
        board = pd.read_csv(board_path)
        neg = int(board["n_negative"].sum())
        tot = int(board["n"].sum())
        checks.append({"name": "corruption measurements negative",
                       "got": float(neg), "expected": float(g["corruption_measurements"]),
                       "ok": neg == tot == int(g["corruption_measurements"])})
        checks.append({"name": "corruption types",
                       "got": float(board["corruption"].nunique()),
                       "expected": float(g["corruption_types"]),
                       "ok": board["corruption"].nunique() == int(g["corruption_types"])})
    result["checks"] = checks
    result["passed"] = int(sum(c["ok"] for c in checks))
    result["failed"] = int(len(checks) - result["passed"])
    return result
