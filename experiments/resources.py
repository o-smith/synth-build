"""CPU resource controls shared by experiment scripts."""

from __future__ import annotations

import os
import sys

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def configure_cpu_threads(num_threads: int = 1) -> None:
    """Limit native thread pools so process-level parallelism stays bounded."""
    threads = max(1, int(num_threads))
    for name in THREAD_ENV_VARS:
        os.environ[name] = str(threads)

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(max(1, min(threads, 2)))
        except Exception:
            pass
