import time
from collections import defaultdict
from contextlib import contextmanager


class LatencyProfiler:
    def __init__(self):
        self.records: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def measure(self, stage: str):
        start = time.perf_counter()
        yield
        self.records[stage].append((time.perf_counter() - start) * 1000)

    def record(self, stage: str, ms: float):
        self.records[stage].append(ms)

    def summary(self) -> dict[str, dict]:
        out = {}
        for stage, times in self.records.items():
            arr = sorted(times)
            n = len(arr)
            mean = sum(arr) / n
            out[stage] = {
                "mean_ms": mean,
                "p50_ms":  arr[n // 2],
                "p95_ms":  arr[int(n * 0.95)],
                "fps":     1000.0 / mean if mean > 0 else float("inf"),
                "count":   n,
            }
        return out

    def total_mean_ms(self) -> float:
        return sum(v["mean_ms"] for v in self.summary().values())

    def reset(self):
        self.records.clear()
