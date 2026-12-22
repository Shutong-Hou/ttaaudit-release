"""Command line entry point: ``python -m ttaaudit <tier> ...``."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from . import __version__
from .benchmark import load_benchmark, run_benchmark
from .halves import split_half_audit
from .report import halves_report, suites_report, table_report
from .tables import audit_table, checklist

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _emit(text, path):
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print("wrote", path)
    else:
        print(text)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _write_json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(obj), fh, indent=2, allow_nan=False)
    print("wrote", path)


def cmd_table(a):
    df = pd.read_csv(a.csv)
    rep = audit_table(df, method=a.method, domain=a.domain, zs=a.zs, gain=a.gain,
                      n_boot=a.n_boot, insample=a.insample, heldout=a.heldout)
    if a.json:
        _write_json(rep, a.json)
    if a.out or not a.json:
        _emit(table_report(rep), a.out)


def cmd_check(a):
    df = pd.read_csv(a.csv)
    rep = audit_table(df, method=a.method, domain=a.domain, zs=a.zs, gain=a.gain,
                      n_boot=a.n_boot, insample=a.insample, heldout=a.heldout)
    print("Reporting checklist")
    for item in checklist(rep):
        print("  [%s] %-52s %s" % ("x" if item["status"] == "ok" else " ", item["item"],
                                   item["value"]))
    print("\npooled %+.3f  within %+.3f  FE %+.3f (SE %.3f)"
          % (rep["pooled_rho"], rep["within_method_rho"], rep["fe_slope"], rep["fe_slope_se"]))


def cmd_halves(a):
    z = np.load(a.npz)
    missing = [k for k in ("features", "labels", "protos") if k not in z]
    if missing:
        sys.exit("npz is missing keys: %s" % ", ".join(missing))
    res = split_half_audit(z["features"], z["labels"], z["protos"],
                           seeds=tuple(range(1, a.seeds + 1)), q=a.q,
                           pseudo_labels=a.pseudo)
    if a.json:
        _write_json(res, a.json)
    if a.out or not a.json:
        _emit(halves_report(a.name, res), a.out)


def cmd_suite(a):
    res = run_benchmark(a.csv)
    if a.json:
        _write_json({k: v for k, v in res.items() if k != "rows"}, a.json)
    if a.out or not a.json:
        _emit(suites_report(res), a.out)
    if res["has_golden"] and res["failed"]:
        sys.exit(1)


def cmd_selftest(a):
    ok = True

    res = run_benchmark(None)
    print("[suite] %d/%d golden checks" % (res["passed"], res["passed"] + res["failed"]))
    ok &= res["failed"] == 0

    corpus = pd.read_csv(os.path.join(DATA, "meta_corpus_126.csv"))
    rep = audit_table(corpus, method="method", domain="domain", zs="zs", gain="delta")
    print("[table] pooled %+.3f  within %+.3f  FE %+.4f (SE %.4f)  n=%d" %
          (rep["pooled_rho"], rep["within_method_rho"], rep["fe_slope"],
           rep["fe_slope_se"], rep["n_pairs"]))
    ok &= (rep["n_pairs"] == 126 and abs(rep["pooled_rho"] + 0.480) < 0.01
           and abs(rep["within_method_rho"] + 0.128) < 0.01
           and abs(rep["fe_slope"] + 0.0415) < 0.001
           and abs(rep["fe_slope_se"] - 0.021) < 0.001)

    print("[selftest]", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


def build_parser():
    p = argparse.ArgumentParser(prog="ttaaudit",
                                description="Held-out audit toolkit for TTA claims.")
    p.add_argument("--version", action="version", version="ttaaudit " + __version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_table(sp):
        sp.add_argument("--csv", required=True)
        sp.add_argument("--method", default="method")
        sp.add_argument("--domain", default="domain")
        sp.add_argument("--zs", default="zs")
        sp.add_argument("--gain", default="gain")
        sp.add_argument("--insample", default=None)
        sp.add_argument("--heldout", default=None)
        sp.add_argument("--n-boot", type=int, default=2000)

    sp = sub.add_parser("table", help="audit any published (method, domain) table")
    common_table(sp)
    sp.add_argument("--out", default=None)
    sp.add_argument("--json", default=None)
    sp.set_defaults(func=cmd_table)

    sp = sub.add_parser("check", help="print the four-line reporting checklist")
    common_table(sp)
    sp.set_defaults(func=cmd_check)

    sp = sub.add_parser("halves", help="split-half audit on cached features")
    sp.add_argument("--npz", required=True, help="keys: features, labels, protos")
    sp.add_argument("--name", default="domain")
    sp.add_argument("--seeds", type=int, default=5)
    sp.add_argument("--q", type=float, default=0.5)
    sp.add_argument("--pseudo", action="store_true", help="fit on pseudo-labels")
    sp.add_argument("--out", default=None)
    sp.add_argument("--json", default=None)
    sp.set_defaults(func=cmd_halves)

    sp = sub.add_parser("suite", help="run the released 10-domain benchmark")
    sp.add_argument("--csv", default=None, help="your own table in the same schema")
    sp.add_argument("--out", default=None)
    sp.add_argument("--json", default=None)
    sp.set_defaults(func=cmd_suite)

    sp = sub.add_parser("selftest", help="regression test of the released artefacts")
    sp.set_defaults(func=cmd_selftest)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
