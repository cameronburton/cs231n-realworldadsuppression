import time
from collections import defaultdict
from contextlib import contextmanager


class Timer:
    def __init__(self):
        self.records: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def measure(self, stage: str):
        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.records[stage].append(elapsed_ms)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for stage, times in self.records.items():
            arr = sorted(times)
            n = len(arr)
            out[stage] = {
                "mean_ms": sum(arr) / n,
                "p50_ms": arr[n // 2],
                "p95_ms": arr[int(n * 0.95)],
                "count": n,
            }
        return out
