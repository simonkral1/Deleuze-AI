from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any


logger = logging.getLogger("deleuze_ai")


@contextmanager
def log_span(name: str, **metadata: Any):
    """Lightweight span logger for timing critical sections."""
    start = time.perf_counter()
    logger.info("span.start", extra={"span": name, **metadata})
    try:
        yield
    finally:
        duration_ms = (time.perf_counter() - start) * 1000
        logger.info("span.end", extra={"span": name, "duration_ms": duration_ms, **metadata})

