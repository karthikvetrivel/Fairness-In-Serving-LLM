from collections import deque
from typing import Dict, List, Optional, Tuple

from .counter import VirtualTokenCounter


class VTCScheduler:
    """Fair scheduling policy based on Virtual Token Counter (Algorithm 2).

    Maintains per-client request queues and delegates service tracking to
    VirtualTokenCounter. Selects the next request by picking the client with
    the smallest virtual counter.
    """

    def __init__(self, input_price: float = 1.0, output_price: float = 2.0,
                 client_weights: Optional[Dict[str, float]] = None):
        self.counter = VirtualTokenCounter(input_price, output_price)
        self.client_queues: Dict[str, deque] = {}
        if client_weights:
            self.counter.set_weights(client_weights)

    # ------------------------------------------------------------------
    # Monitoring stream: request arrival (Algo 2 lines 5-14)
    # ------------------------------------------------------------------

    def on_request_arrival(self, req, client_id: str):
        """Register an incoming request and apply counter lift if needed."""
        self.counter.ensure_client(client_id)

        was_empty = (client_id not in self.client_queues
                     or len(self.client_queues[client_id]) == 0)

        if client_id not in self.client_queues:
            self.client_queues[client_id] = deque()
        self.client_queues[client_id].append(req)

        if was_empty:
            active = [c for c, q in self.client_queues.items() if len(q) > 0]
            self.counter.lift(client_id, active)

    # ------------------------------------------------------------------
    # Execution stream: batch construction (Algo 2 lines 17-26)
    # ------------------------------------------------------------------

    def select_next(self) -> Optional[Tuple[str, object]]:
        """Pick the next (client_id, request) from the client with the smallest counter.

        Skips aborted requests. Returns None when no eligible request exists.
        """
        while True:
            active = [c for c, q in self.client_queues.items() if len(q) > 0]
            if not active:
                return None

            client_id = self.counter.min_client(active)
            queue = self.client_queues[client_id]

            # Drain aborted requests at the head
            while queue and queue[0].aborted:
                queue.popleft()

            if not queue:
                continue
            return client_id, queue[0]

    def pop_request(self, client_id: str):
        """Remove the head request from a client's queue after it has been scheduled."""
        self.client_queues[client_id].popleft()
        if len(self.client_queues[client_id]) == 0:
            self.counter.record_last_client_left(client_id)

    def record_input_service(self, client_id: str, num_tokens: int):
        """Algo 2 line 24: update counter when a request is added to the batch."""
        self.counter.add_input(client_id, num_tokens)

    def record_output_service(self, client_id: str, num_tokens: int = 1):
        """Algo 2 line 30: update counter after each decode step."""
        self.counter.add_output(client_id, num_tokens)

    def has_waiting_requests(self) -> bool:
        return any(len(q) > 0 for q in self.client_queues.values())

    @property
    def active_client_ids(self) -> List[str]:
        return [c for c, q in self.client_queues.items() if len(q) > 0]
