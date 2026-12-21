# ttaaudit

A held-out audit toolkit for test-time adaptation (TTA) claims, released with
*Score Where You Didn't Fit: A Split-Half Audit and Reporting Standard for
Test-Time Adaptation*.

The toolkit tests two numbers that TTA papers report: the **oracle gain** that
class statistics promise, and the **difficulty--benefit correlation**.

From the repository root the package runs in place, or install it with
`pip install -e .`:

```
python -m ttaaudit selftest    # verify the artefacts (9 golden checks)
python -m ttaaudit suite       # the 10-domain benchmark report
```

## Three tiers

| tier | command | input | what it checks |
|---|---|---|---|
| 1 | `ttaaudit table` | any published `(method, domain)` CSV | pooled vs within-method correlation, fixed-effects slope |
| 2 | `ttaaudit halves` | `features / labels / protos` in `.npz` | in-sample vs held-out class-specific gain |
| 3 | `ttaaudit suite` | the bundled benchmark | 10 natural domains + 4 CIFAR splits + 152 corruption measurements |

Tier 1 needs no features, so it runs on a table copied out of a published PDF.
Tier 2 needs cached features and is the protocol from Section 2 of the paper.
Tier 3 is a regression test for the released numbers.

## Tier 1: audit a published table

```bash
ttaaudit table --csv results.csv --method method --domain dataset --zs zs --gain gain
ttaaudit check --csv results.csv          # four-line reporting checklist
```

`results.csv` needs one row per `(method, domain)` pair. Optional
`--insample` / `--heldout` columns add the oracle-gain check.

A reported *in-sample* class-specific oracle can be screened without features:

```python
from ttaaudit import mp_screen
mp_screen(in_sample=18.4, n_per_class=150, dim=455)
# {'factor': 7.52, 'implied_heldout': 2.45, 'screen_only': True, ...}
```

The noise-edge factor `(1 + sqrt(dim / n_per_class))**2` says whether the claimed
oracle is even the right order of magnitude. It is a screen, not a correction:
across the paper's ten domains the implied/measured ratio spans 0.19--3.96, so no
single calibration constant exists and a split-half measurement is still the
instrument.

## Tier 2: split-half audit on your own features

```python
import numpy as np
from ttaaudit import split_half_audit

z = np.load("my_domain.npz")       # features [N, d], labels [N], protos [C, d]
res = split_half_audit(z["features"], z["labels"], z["protos"], seeds=(1, 2, 3, 4, 5))
print(res["summary"])              # zs, a0_ho, cs_ho, cs_is, inflation
```

or

```bash
ttaaudit halves --npz my_domain.npz --name ImageNet-R --seeds 5
ttaaudit halves --npz my_domain.npz --pseudo        # fit on pseudo-labels
```

The protocol inverts the pooled spectrum down to a relative floor of
$10^{-3}\lambda_{\max}$ (399--460 of the 512 directions on the paper's
domains), estimates the class-specific deviation with Ledoit--Wolf shrinkage and
a zero-sum correction, sweeps the dose on a disjoint half, and reports the same
term fitted and scored on the same samples: the in-sample arm refits on the
whole domain under true labels (seed-independent), or on the pseudo-labelled fit
half with `--pseudo`.

## Tier 3: the released benchmark

`ttaaudit/data/audit_benchmark.csv` has one row per domain:

| column | meaning |
|---|---|
| `domain`, `family` | domain name; `natural` or `cifar` |
| `n_test`, `C`, `n_c` | test images, classes, test images per class |
| `zs` | zero-shot accuracy (%) |
| `shared_gain` | first-order term (pp), held out |
| `cs_heldout` | class-specific term (pp), fitted on one half, scored on the other |
| `cs_insample` | the same term fitted and scored on the same samples |
| `total_heldout` | `shared_gain + cs_heldout` |

`meta_corpus_126.csv` merges the four dataset aliases (Pets/OxfordPets,
Cars/StanfordCars, Flowers/Flowers102, Aircraft/FGVCAircraft) so that one
dataset is one cluster, which is the 23-cluster corpus of the paper.

`audit_golden.json` holds the values printed in the paper
(`6.26 / 5.43 / 0.83 / 8.46 / 1.54`, 19 corruption types, 152 negative
measurements). `ttaaudit suite` recomputes them from the CSV and reports
PASS/FAIL per check.

To apply the same report to your own run, produce a CSV with the same columns
and pass it with `--csv`; the golden comparison is then skipped and the summary
is printed.

## Notes

- Tier 2 falls back to a diagonal shrinkage estimate if scikit-learn is absent;
  the released numbers use Ledoit--Wolf.
- `build_benchmark.py` regenerates the benchmark CSV and the golden file from the
  raw result tables, so the release has no hand-typed numbers.
- Every reported value is in accuracy points unless the column name says
  otherwise.
