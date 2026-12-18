# -*- coding: utf-8 -*-
"""Build the released audit benchmark from the raw result CSVs.

The benchmark has one row per domain. `zs`, `shared_gain`, `cs_heldout`,
`cs_insample` and `total_heldout` are accuracy points. The CIFAR rows carry only
the class-specific term, because those splits were run in the QDA-vs-LDA form.

Usage (from the repository root):
    python ttaaudit/data/build_benchmark.py --res-d fc_rda_experiments/res_d
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NATURAL = ["ImageNet-R", "ImageNet-A",
           "OfficeHome-Art", "OfficeHome-Clipart", "OfficeHome-Product", "OfficeHome-Real_World",
           "DomainNet-real", "DomainNet-clipart", "DomainNet-sketch", "DomainNet-painting"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-d", required=True)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    rd = args.res_d

    m1 = pd.read_csv(os.path.join(rd, "m1_heldout_ceiling.csv"))
    ins = pd.read_csv(os.path.join(rd, "m1b_insample.csv"))
    rows = []
    for dom in NATURAL:
        g = m1[m1.domain == dom]
        if g.empty:
            continue
        i = ins[ins.domain == dom]
        cs_ho = float(g.qda_best_minus_a0.mean()) * 100
        tot = float(g.qda_best_minus_zs.mean()) * 100
        rows.append({
            "domain": dom, "family": "natural",
            "n_test": int(g.N.iloc[0]), "C": int(g.C.iloc[0]),
            "n_c": round(float(g.N.iloc[0]) / float(g.C.iloc[0]), 1),
            "zs": round(float(g.zs.mean()) * 100, 2),
            "shared_gain": round(tot - cs_ho, 2),
            "cs_heldout": round(cs_ho, 2),
            "cs_insample": round(float((i.qda_best - i.a0).mean()) * 100, 2),
            "total_heldout": round(tot, 2),
        })

    e = pd.read_csv(os.path.join(rd, "m1e_cifar_ceiling.csv"))
    g10 = pd.read_csv(os.path.join(rd, "m1g_cifar10_train.csv"))
    cifar = e.groupby("setting").agg(cs=("spec_gain", "mean"), C=("n_classes", "first"),
                                     nc=("n_c_mean", "first"), n=("spec_gain", "size"))
    cifar.loc["CIFAR-10 train"] = [float(g10.spec_gain.mean()), 10,
                                   float(g10.n_c_mean_fit.iloc[0]), len(g10)]
    for setting, r in cifar.iterrows():
        rows.append({
            "domain": setting, "family": "cifar",
            "n_test": "", "C": int(r["C"]), "n_c": round(float(r["nc"]), 1),
            "zs": "", "shared_gain": "", "cs_heldout": round(float(r["cs"]) * 100, 2),
            "cs_insample": "", "total_heldout": "",
        })

    bench = pd.DataFrame(rows)
    bench.to_csv(os.path.join(args.out, "audit_benchmark.csv"), index=False)

    cc = pd.read_csv(os.path.join(rd, "m1f_cifar_c_ceiling.csv"))
    board = (cc.groupby(["dataset", "corruption"])
             .agg(n=("spec_gain", "size"),
                  n_negative=("spec_gain", lambda s: int((s < 0).sum())),
                  mean_gain=("spec_gain", "mean"))
             .reset_index())
    board["mean_gain"] = (board["mean_gain"] * 100).round(2)
    board.to_csv(os.path.join(args.out, "corruption_board.csv"), index=False)

    nat = bench[bench.family == "natural"]
    golden = {
        "version": "0.1.0",
        "tolerance": 0.02,
        "n_natural": int(len(nat)),
        "n_cifar": int((bench.family == "cifar").sum()),
        "cs_heldout_mean": round(float(nat.cs_heldout.mean()), 2),
        "cs_insample_mean": round(float(nat.cs_insample.mean()), 2),
        "total_heldout_mean": round(float(nat.total_heldout.mean()), 2),
        "shared_gain_mean": round(float(nat.shared_gain.mean()), 2),
        "cs_heldout_max": round(float(nat.cs_heldout.max()), 2),
        "cifar_all_negative": bool((bench[bench.family == "cifar"].cs_heldout < 0).all()),
        "corruption_types": int(cc.corruption.nunique()),
        "corruption_measurements": int(len(cc)),
        "corruption_all_negative": bool((cc.spec_gain < 0).all()),
    }
    with open(os.path.join(args.out, "audit_golden.json"), "w", encoding="utf-8") as fh:
        json.dump(golden, fh, indent=2)
    print(bench.to_string(index=False))
    print("\n", json.dumps(golden, indent=2))


if __name__ == "__main__":
    main()
