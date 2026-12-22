# ttaaudit — held-out audit and reporting standard for test-time adaptation

Anonymous release accompanying the submission *Score Where You Didn't Fit:
A Split-Half Audit and Reporting Standard for Test-Time Adaptation*.

The repository contains the `ttaaudit` package (three tiers), its benchmark
data and the released result tables behind the paper's headline numbers.
No author-identifying information is included.

## What the two instruments are

1. **Split-half audit.** Fit the class statistics on one half of a domain,
   score the other half; the stored (in-sample) oracle reading minus the
   held-out reading is the inflation. On ten natural domains the
   class-specific term reads `+8.46` in sample and `+0.83` held out
   (`10.2x`), and the mean is equivalent to zero within `+-1.5` points
   (largest domain `+1.54`). Re-extracted with the official OpenAI CLIP
   encoder (QuickGELU) on the same ten domains, the term reads `+7.26` in
   sample and `+0.67` held out (`10.8x`, largest domain `+1.32`). The in-sample
   arm refits on every sample it scores: the whole domain under true labels,
   or the pseudo-labelled fit half with `--pseudo`.
2. **Within-method reporting rule.** Score the difficulty--benefit
   correlation within method/protocol, not pooled: on the 126-point corpus
   the pooled Spearman correlation is `-0.480` against `-0.128` within
   method.

Five reporting rules: (1) print oracle gains as an in-sample/held-out pair;
(2) print pooled and within-method correlations (or the fixed-effects
slope); (3) separate first- and second-order gains by switching the
second-order dose off; (4) state each number's verification level (official
code, re-implementation, or transcription); (5) print per-method `n` and
intervals.

## Quick start (no GPU, no datasets)

```bash
pip install -e .
ttaaudit selftest     # 9 golden checks + the 126-point corpus
ttaaudit suite        # the 10-domain benchmark report
```

From the repository root you can also run `python -m ttaaudit selftest`.

## Layout

```
ttaaudit/                 the package
  cli.py                  command-line entry point
  tables.py               Tier 1: table-level audit, pooled vs within-method
  halves.py               Tier 2: split-half audit on cached features
  benchmark.py            Tier 3: the released benchmark + golden checks
  data/audit_benchmark.csv      ten natural domains + four CIFAR partitions
  data/corruption_board.csv     the 152 corruption measurements
  data/meta_corpus_126.csv      the 126-point (method, domain) corpus
  data/audit_golden.json        values printed in the paper
results/                  released result tables behind the paper
  qg_split_summary.csv    official-encoder (OpenAI CLIP QuickGELU) split-half
                          audit, ten domains (per-domain CSVs alongside)
  official_oga.csv        official OGA release vs our re-implementation
                          (ImageNet-R)
  a1_official_dmn.csv     official DMN release on ImageNet-A/R against its
                          seven-template zero-shot baseline
  a2_official_transclip.csv  official TransCLIP release on ImageNet-A/R
  bench_table_105.csv     transcribed TTA-VLM benchmark table (7 methods x 15
                          datasets, CLIP-ResNet50) used for the worked correction
  bench_table_summary.csv pooled / within-method / per-method statistics of it
  t3a_diagnosis.csv       T3A buffer diagnosis (purity, displacement, keep-all)
  mp_correction.csv       noise-edge factor per domain
  mp_screen_summary.csv   summary of the noise-edge screen
  ladder.csv              the four-object inflation ladder
pyproject.toml
```

## The three tiers

| tier | command | input |
|---|---|---|
| 1 | `ttaaudit table --csv results.csv` | any published `(method, domain)` table |
| 2 | `ttaaudit halves --npz domain.npz` | cached `features`, `labels`, `protos` |
| 3 | `ttaaudit suite` | the bundled benchmark |

Tier 1 needs no features and runs on a table copied out of a published PDF;
Tier 2 implements the split-half protocol of the paper; Tier 3 recomputes
every reported aggregate from the bundled CSV and compares it with
`audit_golden.json`.

## Licence

MIT (see `LICENSE`).
