"""Computation layer. No LLM calls live here — only real statistics (Step 3).

The fits in this package are thousands of tiny optimisations, not a few large
ones. BLAS thread pools cost more to spin up than the work they perform at that
size, so threading is pinned to one before numpy is imported. Measured on the
reference population this roughly halves wall-clock time.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
