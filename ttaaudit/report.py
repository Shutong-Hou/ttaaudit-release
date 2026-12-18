"""Markdown rendering for the three tiers."""
from __future__ import annotations

import numpy as np


def _f(x, n=3):
    return "n/a" if x is None else f"{x:+.{n}f}"


def table_report(rep):
    lines = [
        "# Table audit",
        "",
        f"Pairs: {rep['n_pairs']} | methods: {rep['n_methods']} | domains: {rep['n_domains']}",
        "",
        "| quantity | value | 95% interval |",
        "|---|---|---|",
        f"| pooled Spearman rho | {_f(rep['pooled_rho'])} (p={rep['pooled_p']:.3g}) | "
        f"[{_f(rep['pooled_ci95'][0])}, {_f(rep['pooled_ci95'][1])}] |",
        f"| within-method rho | {_f(rep['within_method_rho'])} (p={rep['within_p']:.3g}) | "
        f"[{_f(rep['within_ci95'][0])}, {_f(rep['within_ci95'][1])}] |",
        f"| squared-association drop | "
        f"{'n/a' if rep['rho2_drop'] is None else '%.1f%%' % (100 * rep['rho2_drop'])} | |",
        f"| fixed-effects slope | {_f(rep['fe_slope'], 4)} (SE {rep['fe_slope_se']:.4f}, "
        f"n={rep['fe_n']}) | |",
        "",
        "## Per method",
        "",
        "| method | n | rho | p |",
        "|---|---|---|---|",
    ]
    for r in sorted(rep["per_method"], key=lambda z: z["rho"]):
        lines.append(f"| {r['method']} | {r['n']} | {_f(r['rho'])} | {r['p']:.3g} |")
    return "\n".join(lines)


def suites_report(res):
    s = res["summary"]
    lines = [
        "# Held-out audit suite",
        "",
        f"Domains: {s['n_domains']} ({s['n_natural']} natural, {s['n_cifar']} CIFAR) | "
        f"positive class-specific domains: {s['cs_positive_domains']}/{s['n_natural']}",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| held-out class-specific mean | {_f(s['cs_heldout_mean'], 2)} pp |",
        f"| held-out class-specific max | {_f(s['cs_heldout_max'], 2)} pp |",
        f"| total held-out gain mean | {_f(s['total_heldout_mean'], 2)} pp |",
        f"| shared first-order mean | {_f(s['shared_gain_mean'], 2)} pp |",
        f"| in-sample class-specific mean | {_f(s['cs_insample_mean'], 2)} pp |",
        f"| inflation | {s['inflation']:.1f}x |",
    ]
    if res["has_golden"]:
        lines += ["", "## Checks against the released golden values", "",
                  "| check | got | expected | result |", "|---|---|---|---|"]
        for c in res["checks"]:
            lines.append(f"| {c['name']} | {c['got']:.3g} | {c['expected']:.3g} | "
                         f"{'PASS' if c['ok'] else 'FAIL'} |")
        lines += ["", f"**{res['passed']}/{res['passed'] + res['failed']} checks passed.**"]
    return "\n".join(lines)


def halves_report(name, res):
    s = res["summary"]
    st = res["settings"]
    lines = [
        f"# Split-half audit: {name}",
        "",
        f"seeds={st['seeds']} | q={st['q']} | pseudo_labels={st['pseudo_labels']}",
        "",
        "| metric | held out | in sample |",
        "|---|---|---|",
        f"| zero-shot accuracy | {100 * s['zs']:.2f} | -- |",
        f"| alpha=0 readout | {100 * s['a0_ho']:.2f} | {100 * s['a0_is']:.2f} |",
        f"| class-specific gain, best dose | {100 * s['cs_ho']:+.2f} pp | "
        f"{100 * s['cs_is']:+.2f} pp |",
        f"| class-specific gain, fixed dose | {100 * s['cs_ho_fixed']:+.2f} pp | "
        f"{100 * s['cs_is_fixed']:+.2f} pp |",
        "",
        ("In-sample inflation of the class-specific term: **%.1fx**." % s["inflation"]
         if np.isfinite(s["inflation"])
         else "In-sample inflation: n/a (the held-out term is zero)."),
    ]
    return "\n".join(lines)
