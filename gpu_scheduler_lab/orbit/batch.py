"""Discrete event replay for Mini's single-worker placement scope.

Existing reservations remain held. Only new decisions release resources, exactly once at
the end of the supplied duration. Queue order is a model, not a database transaction.
"""

from __future__ import annotations

import heapq
from collections import Counter
from copy import deepcopy
from datetime import datetime

from gpu_scheduler_lab.orbit.placement import nvidia_devices, rank
from gpu_scheduler_lab.orbit.results import summarize
from gpu_scheduler_lab.orbit.timeline import timeline
from gpu_scheduler_lab.orbit.validation import MAX_BATCH_EVALUATIONS, Row


def _eligible(task: Row) -> bool:
    return task["status"] == "queued" and not (
        task["runtime_type"] == "kubernetes" and task["gpu_count"] > 0
    )


def _reserve(worker: Row, task: Row, ids: list[str], direction: int) -> None:
    worker["running_tasks"] += direction
    worker["reserved_cpu_millicores"] += direction * task["cpu_millicores"]
    worker["reserved_memory_mb"] += direction * task["memory_mb"]
    for device in worker["gpu_devices"]:
        if device["id"] in ids:
            if device["allocated"] == (direction > 0):
                raise RuntimeError("inconsistent device reservation")
            device["allocated"] = direction > 0


def _event(now: float, event: str, job: Row) -> Row:
    return {
        "time": now,
        "event": event,
        "job_id": job["id"],
        "nodes": job["nodes"],
        "gpu_device_ids": job["gpu_device_ids"],
        "reason": job["reason"] if event in {"JOB_START", "JOB_REJECT"} else None,
    }


def _pending_job(task: Row) -> Row:
    return {
        "id": task["id"],
        "tenant": task["project_id"],
        "status": "pending",
        "arrival": task["arrival_time"],
        "duration": task["duration_seconds"],
        "duration_source": task["duration_source"],
        "queue_order": task["queue_order"],
        "gpu_count": task["gpu_count"],
        "start": None,
        "end": None,
        "wait": None,
        "jct": None,
        "nodes": [],
        "segments": [],
        "gpu_device_ids": [],
        "rejected": {},
        "reason": "No feasible worker before the last event.",
    }


def run_batch(snapshot: Row, policy: str) -> Row:
    workers = deepcopy(snapshot["workers"])
    by_id = {w["id"]: w for w in workers}
    offline = {w["id"] for w in workers if w["status"] != "online"}
    capacity: dict[str, int] = {}
    reserved: dict[str, int] = {}
    memories: dict[str, int] = {}
    for worker in workers:
        cards = [d for d in nvidia_devices(worker) if d["healthy"]]
        capacity[worker["id"]] = len(cards)
        if worker["status"] == "online":
            reserved[worker["id"]] = sum(d["allocated"] for d in cards)
        memories.update({d["id"]: d["memory_total_mb"] for d in cards})

    tasks = sorted(
        (t for t in snapshot["tasks"] if _eligible(t)),
        key=lambda t: (t["arrival_time"], t["queue_order"], t["id"]),
    )
    if not tasks:
        raise ValueError("no queued tasks in the Mini batch placement scope")
    jobs = {task["id"]: _pending_job(task) for task in tasks}
    trace: list[Row] = []
    pending: list[Row] = []
    completions: list[tuple[float, str]] = []
    source_tasks = {task["id"]: task for task in tasks}
    index = evaluations = 0
    now = memory_area = 0.0
    occupied_memory = requested_memory = 0
    memory_known = not any(reserved.values())

    interval = snapshot["policy"].get("aging_interval_seconds")
    captured = datetime.fromisoformat(snapshot["captured_at"])
    queued_age = {
        t["id"]: (captured - datetime.fromisoformat(t["queued_at"])).total_seconds()
        for t in tasks
        if interval is not None and t.get("queued_at") is not None
    }

    def queue_key(task: Row) -> tuple[int, int, str]:
        # Queue history changes priority, never the start of the simulated wait.
        priority = task["priority"]
        if interval is not None and task["id"] in queued_age:
            elapsed = max(0.0, queued_age[task["id"]] + now)
            priority = min(100, priority + int(elapsed // interval))
        return -priority, task["queue_order"], task["id"]

    while index < len(tasks) or completions:
        arrival = tasks[index]["arrival_time"] if index < len(tasks) else float("inf")
        next_time = min(arrival, completions[0][0] if completions else float("inf"))
        if occupied_memory:
            memory_area += (next_time - now) * (1 - requested_memory / occupied_memory)
        now = next_time

        # At equal times release completed allocations before accepting new arrivals.
        while completions and completions[0][0] == now:
            _, task_id = heapq.heappop(completions)
            task, job = source_tasks[task_id], jobs[task_id]
            ids = job["gpu_device_ids"]
            _reserve(by_id[job["nodes"][0]], task, ids, -1)
            occupied_memory -= sum(memories[g] for g in ids)
            requested_memory -= task["gpu_memory_mb"] * task["gpu_count"]
            trace.append(_event(now, "JOB_COMPLETE", job))
        while index < len(tasks) and tasks[index]["arrival_time"] == now:
            task = tasks[index]
            pending.append(task)
            trace.append(_event(now, "JOB_ARRIVAL", jobs[task["id"]]))
            index += 1

        deferred: list[Row] = []
        pending.sort(key=queue_key)
        for task in pending:
            evaluations += max(1, len(workers))
            if evaluations > MAX_BATCH_EVALUATIONS:
                raise ValueError("batch placement evaluation limit exceeded")
            decision, score = rank(task, workers, policy)
            job = jobs[task["id"]]
            # 资源释放后可能再次尝试。这里只保留本轮拒因，不能用最终值倒推每一轮等待。
            job["rejected"] = decision["rejected"]
            selected = decision["worker_id"]
            if selected is None:
                causes = Counter(decision["rejected"].values())
                job["reason"] = "No feasible worker. " + ", ".join(
                    f"{reason} × {count}" for reason, count in sorted(causes.items())
                )
                deferred.append(task)
                continue

            ids = decision["gpu_device_ids"]
            _reserve(by_id[selected], task, ids, 1)
            occupied_memory += sum(memories[g] for g in ids)
            requested_memory += task["gpu_memory_mb"] * task["gpu_count"]
            if ids and not task["gpu_memory_mb"]:
                memory_known = False
            end = now + task["duration_seconds"]
            if end <= now:
                raise ValueError("duration is below simulation clock resolution")
            job.update(
                status="completed",
                start=now,
                end=end,
                wait=now - task["arrival_time"],
                jct=end - task["arrival_time"],
                nodes=[selected],
                gpu_device_ids=ids,
                segments=[{"node": selected, "start": now, "end": end, "gpu_count": len(ids)}],
                score=list(score) if score is not None else [],
                reason=f"{policy}: {selected} had the minimum feasible score {score}.",
            )
            trace.append(_event(now, "JOB_START", job))
            heapq.heappush(completions, (end, task["id"]))
        pending = deferred

    for task in pending:
        trace.append(_event(now, "JOB_REJECT", jobs[task["id"]]))
    if workers != snapshot["workers"]:
        raise RuntimeError("simulation failed to restore the initial reservations")
    rows = list(jobs.values())
    usage = timeline(rows, trace, capacity, reserved, offline, now)
    batch_scope = (
        snapshot["source"] in {"MINI", "FAKE_RUNTIME"} and snapshot["policy"]["mode"] == "global"
    )
    result = summarize(
        policy,
        rows,
        trace,
        usage,
        memory_waste=memory_area / now
        if memory_known and now and any(s["used"] for s in usage)
        else None,
        sla_violation_rate=None,
        tenants_known=True,
        fidelity="exact_mini_batch" if batch_scope else "lab_research_only",
        preemptions=None,
        recovery_cost=None,
    )
    result["excluded"] = {
        "not_queued": sum(t["status"] != "queued" for t in snapshot["tasks"]),
        "kubernetes_accelerator_admission": sum(
            t["status"] == "queued" and not _eligible(t) for t in snapshot["tasks"]
        ),
    }
    return result
