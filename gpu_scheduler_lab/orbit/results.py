"""ORBIT result summaries computed from completed jobs and actual event intervals."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean

from gpu_scheduler_lab.metrics.fairness import jains_fairness_index
from gpu_scheduler_lab.metrics.latency import percentile
from gpu_scheduler_lab.orbit.validation import Row


def _tenant_summary(jobs: list[Row]) -> list[Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for job in jobs:
        groups[job["tenant"]].append(job)
    summaries: list[Row] = []
    for tenant, rows in sorted(groups.items()):
        done = [row for row in rows if row["end"] is not None]
        # As in Lab's service quality metric, demand and turnaround are card-weighted.
        # CPU-only jobs in a Mini batch contribute one task-second per second.
        demand = math.fsum(row["duration"] * max(1, row["gpu_count"]) for row in rows)
        completed = math.fsum(row["duration"] * max(1, row["gpu_count"]) for row in done)
        turnaround = math.fsum(row["jct"] * max(1, row["gpu_count"]) for row in done)
        efficiency = min(1.0, completed / turnaround) if turnaround else 0.0
        summaries.append(
            {
                "id": tenant,
                "submitted": len(rows),
                "completed": len(done),
                "mean_wait": fmean(row["wait"] for row in done) if done else None,
                "mean_jct": fmean(row["jct"] for row in done) if done else None,
                "service_quality": completed / demand * efficiency,
            }
        )
    return summaries


def summarize(
    policy: str,
    jobs: list[Row],
    trace: list[Row],
    timeline: list[Row],
    *,
    memory_waste: float | None,
    sla_violation_rate: float | None,
    fidelity: str,
    tenants_known: bool,
    preemptions: int | None,
    recovery_cost: float | None,
) -> Row:
    done = [j for j in jobs if j["end"] is not None]
    waits = [j["wait"] for j in done]
    span = max(j["end"] for j in done) - min(j["arrival"] for j in jobs) if done else None
    tenants = _tenant_summary(jobs)
    qualities = [tenant["service_quality"] for tenant in tenants]
    busy = math.fsum((p["end"] - p["start"]) * p["used"] for p in timeline)
    capacity = math.fsum((p["end"] - p["start"]) * p["capacity"] for p in timeline)
    fragmentation_area = math.fsum(
        (p["end"] - p["start"]) * 4.0 * p["used"] * (1.0 - p["used"] / p["capacity"])
        for p in timeline
        if p["capacity"]
    )
    metrics = {
        "submitted": len(jobs),
        "completed": len(done),
        "utilization": busy / capacity if capacity else None,
        "mean_wait": fmean(waits) if waits else None,
        "p50_wait": percentile(waits, 0.5) if waits else None,
        "p95_wait": percentile(waits, 0.95) if waits else None,
        "p99_wait": percentile(waits, 0.99) if waits else None,
        "mean_jct": fmean(j["jct"] for j in done) if done else None,
        "makespan": span,
        "throughput": len(done) / span if span else None,
        "sla_violation_rate": sla_violation_rate,
        "jain_fairness": min(1.0, jains_fairness_index(qualities))
        if tenants_known and any(qualities)
        else None,
        "fragmentation": fragmentation_area / capacity if capacity else None,
        "memory_waste": memory_waste,
        "preemptions": preemptions,
        "recovery_cost": recovery_cost,
    }
    return {
        "policy": policy,
        "mapping_fidelity": fidelity,
        "metrics": metrics,
        "jobs": jobs,
        "trace": trace,
        "timeline": timeline,
        "tenants": tenants,
    }
