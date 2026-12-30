"""Project Lab's native simulator into the ORBIT result contract."""

from __future__ import annotations

import math

from gpu_scheduler_lab.orbit.results import summarize
from gpu_scheduler_lab.orbit.timeline import native_trace, timeline
from gpu_scheduler_lab.orbit.validation import MAX_EVENTS, Row
from gpu_scheduler_lab.queues.hierarchy import DEFAULT_QUEUE
from gpu_scheduler_lab.scenario import Scenario
from gpu_scheduler_lab.schedulers import create_scheduler
from gpu_scheduler_lab.simulator.engine import Simulator


def run_native(scenario: Scenario, policy: str, *, tenants_known: bool = True) -> Row:
    simulator = Simulator.from_scenario(scenario, create_scheduler(policy, scenario))
    result = simulator.run(event_limit=MAX_EVENTS)
    trace, segments = native_trace(scenario, result)
    jobs: list[Row] = []
    for job in result.jobs:
        spans = segments[job.id]
        nodes = list(dict.fromkeys(seg["node"] for seg in spans))
        tenant = job.queue_id if job.queue_id != DEFAULT_QUEUE else job.group
        if not tenant:
            tenants_known = False
        if job.rejection_reason:
            reason = job.rejection_reason
        elif job.first_start_time is None:
            reason = "No feasible allocation before the last event."
        else:
            reason = (
                f"{policy}: requested {job.gpu_count} × {job.gpu_memory_gb:g} GiB, "
                f"topology={job.topology_mode.value}, first start at {job.first_start_time:g}s, "
                f"{job.preemption_count} preemptions, {job.recovery_count} recoveries."
            )
        jobs.append(
            {
                "id": job.id,
                "tenant": tenant or "unassigned",
                "status": job.status.value,
                "arrival": job.arrival_time,
                "duration": job.duration,
                "start": job.first_start_time,
                "end": job.completion_time,
                "wait": job.waiting_time,
                "jct": job.turnaround_time,
                "gpu_count": job.gpu_count,
                "nodes": nodes,
                "segments": spans,
                "reason": reason,
                "sla_deadline": job.sla_deadline,
                "preemptions": job.preemption_count,
                "recovery_cost": job.checkpoint_overhead + job.restart_overhead,
            }
        )
    m = result.metrics
    capacity = {n.id: len(n.gpus) for n in scenario.cluster.nodes}
    offline = {n.id for n in scenario.cluster.nodes if not (n.schedulable and n.available)}
    rows = timeline(jobs, trace, capacity, {}, offline, m["simulation_horizon"])
    area = math.fsum((s["end"] - s["start"]) * s["used"] for s in rows)
    if not math.isclose(area, m["busy_gpu_time"], abs_tol=1e-8):
        raise RuntimeError("timeline disagrees with native busy device-seconds")
    output = summarize(
        policy,
        jobs,
        trace,
        rows,
        memory_waste=m["gpu_memory_fragmentation"] if area else None,
        sla_violation_rate=m["sla_violation_rate"] if m["sla_job_count"] else None,
        fidelity="lab_research_only",
        tenants_known=tenants_known,
        preemptions=m["preemption_count"],
        recovery_cost=m["total_checkpoint_overhead"] + m["total_restart_overhead"],
    )
    if output["metrics"]["fragmentation"] is not None:
        output["metrics"]["fragmentation"] = m["gpu_count_fragmentation"]
    output["native_metrics"] = m
    return output
