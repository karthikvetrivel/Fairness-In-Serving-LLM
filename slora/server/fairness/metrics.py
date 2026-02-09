import time
from typing import Dict, Optional


class FairnessMetrics:
    """Tracks service difference between clients (paper Section 5.1).

    Metrics:
    - max_service_diff: max |W_i - W_j| across all client pairs
    - avg_service_diff: average pairwise service difference
    - per-client accumulated service
    """

    def __init__(self, log_interval: float = 10.0):
        self.client_service: Dict[str, float] = {}
        self.log_interval = log_interval
        self._last_log_time: Optional[float] = None

    def record_service(self, client_id: str, amount: float):
        self.client_service[client_id] = self.client_service.get(client_id, 0.0) + amount

    def get_max_service_diff(self) -> float:
        if len(self.client_service) < 2:
            return 0.0
        values = list(self.client_service.values())
        return max(values) - min(values)

    def get_avg_service_diff(self) -> float:
        if len(self.client_service) < 2:
            return 0.0
        values = list(self.client_service.values())
        max_val = max(values)
        # Service difference: sum of (max_service - client_service) for each client
        diffs = [max_val - v for v in values]
        return sum(diffs) / len(diffs)

    def maybe_log(self):
        now = time.time()
        if self._last_log_time is None:
            self._last_log_time = now
            return
        if now - self._last_log_time >= self.log_interval:
            self._last_log_time = now
            if len(self.client_service) >= 2:
                print(f"[Fairness] clients={len(self.client_service)} "
                      f"max_diff={self.get_max_service_diff():.1f} "
                      f"avg_diff={self.get_avg_service_diff():.1f}")
