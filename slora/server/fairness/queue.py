import uuid
from typing import Dict, List, Optional

import numpy as np

from slora.server.io_struct import Batch, Req
from slora.server.router.req_queue import ReqQueue
from .scheduler import VTCScheduler
from .metrics import FairnessMetrics


class FairReqQueue(ReqQueue):
    """Request queue with VTC-based fair scheduling (Algorithm 2).

    Drop-in replacement for ReqQueue that dispatches requests in order of
    least-served client, tracks per-client service via virtual token counters,
    and records fairness metrics.
    """

    def __init__(self, max_total_tokens, batch_max_tokens, running_max_req_size,
                 adapter_dirs, fair_weights,
                 input_price=1, output_price=2) -> None:
        super().__init__(max_total_tokens, batch_max_tokens, running_max_req_size)

        client_weights = {}
        for i, d in enumerate(adapter_dirs):
            client_weights[d] = fair_weights[i] if i < len(fair_weights) else 1
        self.scheduler = VTCScheduler(input_price, output_price, client_weights)
        self.metrics = FairnessMetrics()

    # ------------------------------------------------------------------
    # Monitoring stream
    # ------------------------------------------------------------------

    def append(self, req):
        self.waiting_req_list.append(req)
        self.scheduler.on_request_arrival(req, req.adapter_dir)

    # ------------------------------------------------------------------
    # Execution stream: batch construction (Algo 2 lines 17-28)
    # ------------------------------------------------------------------

    def generate_new_batch(self, current_batch: Batch, lora_ranks: Dict[str, int]):
        if current_batch is not None and len(current_batch.reqs) >= self.running_max_req_size:
            return None
        if not self.scheduler.has_waiting_requests():
            return None

        self._init_cache_list(current_batch, lora_ranks)

        can_run_list: List[Req] = []
        abort_list: List[Req] = []
        new_batch_total_tokens = 0

        while True:
            result = self.scheduler.select_next()
            if result is None:
                break

            client_id, req = result

            if req.aborted:
                abort_list.append(req)
                self.scheduler.pop_request(client_id)
                continue

            if (not self._can_add_new_req(req, lora_ranks)
                    or new_batch_total_tokens + req.input_len > self.batch_max_tokens):
                break

            self.scheduler.pop_request(client_id)
            can_run_list.append(req)
            new_batch_total_tokens += req.input_len

            # Algo 2 line 24: charge input tokens
            self.scheduler.record_input_service(client_id, req.input_len)
            self.metrics.record_service(client_id, req.input_len * self.scheduler.counter.input_price)

        if not can_run_list:
            return None

        new_batch = Batch(uuid.uuid4().hex, can_run_list)
        removed = set(id(r) for r in can_run_list) | set(id(r) for r in abort_list)
        self.waiting_req_list = [r for r in self.waiting_req_list
                                 if id(r) not in removed and not r.aborted]
        return new_batch

    # ------------------------------------------------------------------
    # Decode-step counter update (Algo 2 line 30)
    # ------------------------------------------------------------------

    def update_counter(self, current_batch: Batch):
        for req in current_batch.reqs:
            self.scheduler.record_output_service(req.adapter_dir)
            self.metrics.record_service(req.adapter_dir, self.scheduler.counter.output_price)
        self.metrics.maybe_log()

    def next_batch(self):
        raise NotImplementedError()
