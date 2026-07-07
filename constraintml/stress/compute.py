from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class TimedBlock:
    name: str
    seconds: float


@contextmanager
def wallclock(name: str):
    start = time.perf_counter()
    result = {"name": name, "seconds": None}
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start
