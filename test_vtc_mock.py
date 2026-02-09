"""Minimal mock test for the VTC fair scheduler — no GPU, no torch required.

Directly imports the counter, scheduler, and metrics modules (which have
zero heavy dependencies) without touching the rest of the S-LoRA codebase.

Usage:
    python test_vtc_mock.py
"""
import importlib.util
import os
import sys

_dir = os.path.join(os.path.dirname(__file__), "slora", "server", "fairness")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_dir, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    return mod, spec


counter_mod, counter_spec = _load("counter")
counter_spec.loader.exec_module(counter_mod)
sys.modules["slora.server.fairness.counter"] = counter_mod

scheduler_mod, scheduler_spec = _load("scheduler")
scheduler_mod.__package__ = "slora.server.fairness"
scheduler_spec.loader.exec_module(scheduler_mod)

metrics_mod, metrics_spec = _load("metrics")
metrics_spec.loader.exec_module(metrics_mod)

VTCScheduler = scheduler_mod.VTCScheduler
FairnessMetrics = metrics_mod.FairnessMetrics


# ---------------------------------------------------------------


class MockReq:
    """Minimal stand-in for slora.server.io_struct.Req."""
    def __init__(self, adapter_dir, request_id, input_len=64, max_output_len=32):
        self.adapter_dir = adapter_dir
        self.request_id = request_id
        self.input_len = input_len
        self.max_output_len = max_output_len
        self.output_ids = []
        self.aborted = False
        self.has_generate_finished = False


def simulate(scheduler, metrics, batch_size=8):
    """Run the serve loop, return per-client completion order."""
    running = []
    completions = []  # (step, adapter_dir) when each request finishes

    step = 0
    while True:
        while len(running) < batch_size:
            result = scheduler.select_next()
            if result is None:
                break
            cid, req = result
            scheduler.pop_request(cid)
            scheduler.record_input_service(cid, req.input_len)
            metrics.record_service(cid, req.input_len)
            running.append(req)

        if not running:
            break

        for req in running:
            scheduler.record_output_service(req.adapter_dir)
            metrics.record_service(req.adapter_dir, 1)
            req.output_ids.append(0)
            if len(req.output_ids) >= req.max_output_len:
                req.has_generate_finished = True
                completions.append((step, req.adapter_dir))

        step += 1
        running = [r for r in running if not r.has_generate_finished]

    return completions


def test_equal_load():
    """Both clients send equal requests — they should be served in lockstep."""
    print("=" * 60)
    print("TEST 1: Equal load (50 reqs each, equal weights)")
    print("=" * 60)

    scheduler = VTCScheduler(input_price=1, output_price=2)
    metrics = FairnessMetrics()

    for i in range(50):
        scheduler.on_request_arrival(MockReq("A", f"A-{i}"), "A")
        scheduler.on_request_arrival(MockReq("B", f"B-{i}"), "B")

    completions = simulate(scheduler, metrics)

    sa, sb = metrics.client_service.get("A", 0), metrics.client_service.get("B", 0)
    print(f"  A service: {sa:.0f}   B service: {sb:.0f}")

    ok = sa == sb
    print(f"  Equal service: {'PASS' if ok else 'FAIL'}\n")
    return ok


def test_interleaving():
    """A sends 3x more — while both have pending, they should alternate fairly."""
    print("=" * 60)
    print("TEST 2: Unequal load — interleaving check")
    print("=" * 60)

    scheduler = VTCScheduler(input_price=1, output_price=2)
    metrics = FairnessMetrics()

    rid = 0
    for _ in range(30):
        for _ in range(3):
            scheduler.on_request_arrival(MockReq("A", f"r-{rid}"), "A")
            rid += 1
        scheduler.on_request_arrival(MockReq("B", f"r-{rid}"), "B")
        rid += 1

    # Manually batch to watch who gets picked
    picks = []
    for _ in range(20):
        result = scheduler.select_next()
        if result is None:
            break
        cid, req = result
        picks.append(cid)
        scheduler.pop_request(cid)
        scheduler.record_input_service(cid, req.input_len)

    a_picks = picks.count("A")
    b_picks = picks.count("B")
    print(f"  First 20 picks: A={a_picks}, B={b_picks}")
    print(f"  Sequence: {''.join(picks)}")

    # With equal weights and equal input_len, VTC alternates ABABAB...
    ok = a_picks == b_picks == 10
    print(f"  Equal picks: {'PASS' if ok else 'FAIL'}\n")
    return ok


def test_weighted():
    """A has weight=2 — A should be picked 2x as often as B."""
    print("=" * 60)
    print("TEST 3: Weighted (A=2, B=1) — pick ratio check")
    print("=" * 60)

    scheduler = VTCScheduler(input_price=1, output_price=2,
                             client_weights={"A": 2, "B": 1})
    metrics = FairnessMetrics()

    for i in range(100):
        scheduler.on_request_arrival(MockReq("A", f"A-{i}"), "A")
        scheduler.on_request_arrival(MockReq("B", f"B-{i}"), "B")

    picks = []
    for _ in range(30):
        result = scheduler.select_next()
        if result is None:
            break
        cid, req = result
        picks.append(cid)
        scheduler.pop_request(cid)
        scheduler.record_input_service(cid, req.input_len)

    a_picks = picks.count("A")
    b_picks = picks.count("B")
    ratio = a_picks / b_picks if b_picks > 0 else float("inf")
    print(f"  First 30 picks: A={a_picks}, B={b_picks}  (ratio={ratio:.1f})")
    print(f"  Sequence: {''.join(picks)}")

    # A (weight=2) counter grows at half the rate → A should be picked ~2x more
    ok = 1.5 <= ratio <= 2.5
    print(f"  Ratio ~2.0: {'PASS' if ok else 'FAIL'}\n")
    return ok


def test_counter_lift():
    """Late-arriving client shouldn't starve earlier clients via accumulated credit."""
    print("=" * 60)
    print("TEST 4: Counter lift — late client doesn't get unfair priority")
    print("=" * 60)

    scheduler = VTCScheduler(input_price=1, output_price=2)

    # A sends 10 requests and gets served
    for i in range(10):
        scheduler.on_request_arrival(MockReq("A", f"A-{i}"), "A")

    for _ in range(10):
        result = scheduler.select_next()
        cid, req = result
        scheduler.pop_request(cid)
        scheduler.record_input_service(cid, req.input_len)

    counter_a = scheduler.counter.get("A")
    print(f"  A counter after 10 reqs: {counter_a:.0f}")

    # B arrives late — its counter should be lifted to A's level
    scheduler.on_request_arrival(MockReq("B", f"B-0"), "B")
    counter_b = scheduler.counter.get("B")
    print(f"  B counter after lift: {counter_b:.0f}")

    ok = counter_b >= counter_a
    print(f"  B counter >= A counter: {'PASS' if ok else 'FAIL'}\n")
    return ok


def main():
    results = [test_equal_load(), test_interleaving(), test_weighted(), test_counter_lift()]
    print("=" * 60)
    passed = sum(results)
    print(f"Results: {passed}/{len(results)} passed")
    if all(results):
        print("All tests passed!")
    else:
        print("Some tests failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
