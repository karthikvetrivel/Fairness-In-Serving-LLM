from typing import Dict, Optional


class VirtualTokenCounter:
    """Per-client virtual token counters for fair scheduling (Algorithm 2 from VTC paper).

    Tracks cumulative weighted service received by each client. The counter lift
    mechanism prevents idle clients from accumulating unfair credit.
    """

    def __init__(self, input_price: float = 1.0, output_price: float = 2.0):
        self.input_price = input_price
        self.output_price = output_price
        self.counters: Dict[str, float] = {}
        self.weights: Dict[str, float] = {}
        self._last_client_left: Optional[str] = None

    def set_weights(self, client_weights: Dict[str, float]):
        self.weights = dict(client_weights)

    def _weight(self, client_id: str) -> float:
        return self.weights.get(client_id, 1.0)

    def get(self, client_id: str) -> float:
        return self.counters.get(client_id, 0.0)

    def ensure_client(self, client_id: str):
        if client_id not in self.counters:
            self.counters[client_id] = 0.0

    def lift(self, client_id: str, active_client_ids: list):
        """Counter lift for a client whose queue just became non-empty (Algo 2, lines 7-13).

        Prevents a previously-idle client from being over-served by lifting its
        counter to the minimum of all other active clients' counters.
        """
        other_counters = [
            self.counters[c] for c in active_client_ids
            if c != client_id and c in self.counters
        ]
        if other_counters:
            self.counters[client_id] = max(self.counters[client_id], min(other_counters))
        elif self._last_client_left is not None and self._last_client_left in self.counters:
            self.counters[client_id] = max(
                self.counters[client_id], self.counters[self._last_client_left]
            )

    def record_last_client_left(self, client_id: str):
        self._last_client_left = client_id

    def add_input(self, client_id: str, num_tokens: int):
        """Algo 2 line 24: c_k += w_p * input_length(r)"""
        self.counters[client_id] += num_tokens * self.input_price / self._weight(client_id)

    def add_output(self, client_id: str, num_tokens: int = 1):
        """Algo 2 line 30: c_i += w_q * |decode tokens for client i|"""
        self.counters[client_id] += num_tokens * self.output_price / self._weight(client_id)

    def min_client(self, candidate_ids: list) -> Optional[str]:
        """Algo 2 line 20: argmin over clients with pending requests."""
        if not candidate_ids:
            return None
        return min(candidate_ids, key=lambda c: self.counters.get(c, 0.0))
