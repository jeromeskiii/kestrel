"""Kestrel: a small, dependency-free self-improving trading agent scaffold.

Implements the workflow from the "self-improving AI trading agent" video brief:
strategy config -> trade ledger -> weekly reflection -> single-variable change
-> frozen baseline, with analyst fixes: read-only default, manual write gate,
single-writer lock, realistic costs, and an out-of-sample promotion gate.
"""

__version__ = "0.2.0"
