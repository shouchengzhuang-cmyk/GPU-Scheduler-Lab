"""Replay device ownership changes, including checkpoint holds and fleet events."""

from __future__ import annotations

from collections import Counter, defaultdict

from gpu_scheduler_lab.models.events import EventType
from gpu_scheduler_lab.orbit.validation import Row
from gpu_scheduler_lab.scenario import Scenario
from gpu_scheduler_lab.simulator.engine import SimulationResult

_OFF = {"NODE_FAIL", "CAPACITY_REVOKE"}
_ON = {"NODE_RECOVER", "CAPACITY_RETURN", "NODE_JOIN"}


def native_trace(
    scenario: Scenario,
    result: SimulationResult,
) -> tuple[list[Row], dict[str, list[Row]]]:
    gpu_nodes = {g.id: g.node_id for g in scenario.cluster.gpus}
    active: dict[str, tuple[float, tuple[str, ...]]] = {}
    trace: list[Row] = []
    segments: dict[str, list[Row]] = defaultdict(list)
    for record in result.trace:
        event, job_id, now = record.event, record.job_id, record.time
        fleet = event.value in _ON | _OFF | {"NODE_DRAIN"}
        trace.append(
            {
                "time": now,
                "event": event.value,
                "job_id": None if fleet else job_id,
                "nodes": list(record.node_ids),
                "gpu_device_ids": list(record.gpu_ids),
                "reason": record.detail or None,
            }
        )
        if fleet:
            continue
        opens = bool(record.gpu_ids) and event in {
            EventType.JOB_START,
            EventType.JOB_RESTART,
            EventType.JOB_RESUME,
            EventType.ELASTIC_SCALE_UP,
            EventType.ELASTIC_SCALE_DOWN,
        }
        # During a nonzero checkpoint the cards remain occupied until CHECKPOINT_COMPLETE.
        releases = event in {EventType.JOB_COMPLETE, EventType.JOB_CHECKPOINT_COMPLETE} or (
            event == EventType.JOB_PREEMPT
            and (bool(record.gpu_ids) or "PREEMPT_CAPACITY_REVOKE" in record.detail)
        )
        if (opens or releases) and job_id in active:
            start, ids = active.pop(job_id)
            if now > start:
                for node, count in sorted(Counter(gpu_nodes[g] for g in ids).items()):
                    segments[job_id].append(
                        {
                            "node": node,
                            "start": start,
                            "end": now,
                            "gpu_count": count,
                        }
                    )
        if opens:
            active[job_id] = (now, record.gpu_ids)

    if active:
        raise RuntimeError("simulation ended with unreleased device ownership")
    return trace, segments


def timeline(
    jobs: list[Row],
    trace: list[Row],
    capacity: dict[str, int],
    reserved: dict[str, int],
    offline: set[str],
    horizon: float,
) -> list[Row]:
    """Convert allocation intervals into a piecewise constant timeline per node."""
    changes: dict[str, Counter[float]] = defaultdict(Counter)
    fleet: dict[str, dict[float, str]] = defaultdict(dict)
    for job in jobs:
        for span in job["segments"]:
            delta = changes[span["node"]]
            delta[span["start"]] += span["gpu_count"]
            delta[span["end"]] -= span["gpu_count"]
    for event in trace:
        if event["event"] in _ON | _OFF | {"NODE_DRAIN"}:
            fleet[event["nodes"][0]][event["time"]] = event["event"]
    rows: list[Row] = []
    for node, total in sorted(capacity.items()):
        used = reserved.get(node, 0)
        status = "NODE_FAIL" if node in offline else "NODE_JOIN"
        times = sorted({0.0, horizon} | changes[node].keys() | fleet[node].keys())
        for start, end in zip(times[:-1], times[1:], strict=True):
            used += changes[node][start]
            status = fleet[node].get(start, status)
            available = 0 if status in _OFF else used if status == "NODE_DRAIN" else total
            if not 0 <= used <= available:
                raise RuntimeError("invalid node occupancy in simulation trace")
            if (
                rows
                and rows[-1]["node"] == node
                and rows[-1]["capacity"] == available
                and rows[-1]["used"] == used
            ):
                rows[-1]["end"] = end
            else:
                rows.append(
                    {
                        "node": node,
                        "start": start,
                        "end": end,
                        "used": used,
                        "capacity": available,
                    }
                )
    return rows
