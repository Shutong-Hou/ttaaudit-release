"""ttaaudit -- a held-out audit toolkit for test-time adaptation claims.

Three tiers, one interface:

  tier 1  ``ttaaudit table``   any published (method, domain) table, no features
  tier 2  ``ttaaudit halves``  split-half held-out audit from cached features
  tier 3  ``ttaaudit suite``   the released 10-domain benchmark, checked against
                               the values printed in the paper

Run ``python -m ttaaudit --help``.
"""
from .tables import audit_table, mp_screen
from .halves import split_half_audit
from .benchmark import run_benchmark, load_benchmark

__version__ = "0.1.0"
__all__ = ["audit_table", "mp_screen", "split_half_audit", "run_benchmark",
           "load_benchmark"]
