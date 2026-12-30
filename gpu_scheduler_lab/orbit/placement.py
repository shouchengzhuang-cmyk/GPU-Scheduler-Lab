"""Single-worker placement on sanitized Mini snapshots. No control-plane imports."""

from __future__ import annotations

from typing import Any

type Row = dict[str, Any]


def nvidia_devices(worker: Row) -> list[Row]:
    """Match Mini's worker snapshot inventory, including allocated and unhealthy GPUs."""
    return [
        d
        for d in worker["gpu_devices"]
        if d.get("vendor", "nvidia") == "nvidia" and d.get("kind", "gpu") == "gpu"
    ]


def _free_memory(device: Row) -> int:
    free = device.get("memory_free_mb")
    return int(device["memory_total_mb"] if free is None else free)


def _evaluate(task: Row, worker: Row, devices: list[Row]) -> tuple[str | None, list[str]]:
    if worker["status"] != "online":
        return "worker_not_online", []
    if worker["overcommitted"]:
        return "worker_overcommitted", []
    if worker["running_tasks"] >= worker["concurrency"]:
        return "worker_at_capacity", []
    if task["runtime_type"] not in worker["runtime_types"]:
        return "runtime_mismatch", []
    if (
        worker["reserved_cpu_millicores"] + task["cpu_millicores"]
        > worker["cpu_allocatable_millicores"]
    ):
        return "insufficient_cpu", []
    if worker["reserved_memory_mb"] + task["memory_mb"] > worker["memory_allocatable_mb"]:
        return "insufficient_memory", []
    if any(worker["labels"].get(key) != value for key, value in task["labels"].items()):
        return "label_mismatch", []
    for taint in worker["taints"]:
        if taint.get("effect", "NoSchedule") == "NoSchedule" and not any(
            tol.get("key") == taint.get("key")
            and tol.get("value", taint.get("value")) == taint.get("value")
            for tol in task["tolerations"]
        ):
            return "taint_not_tolerated", []

    available = [d for d in devices if d["healthy"] and not d["allocated"]]
    count = task["gpu_count"]
    if task.get("gpu_model"):
        available = [d for d in available if d["model"] == task["gpu_model"]]
        if len(available) < count:
            return "gpu_model_mismatch", []
    if task["gpu_memory_mb"]:
        available = [d for d in available if _free_memory(d) >= task["gpu_memory_mb"]]
        if len(available) < count:
            return "insufficient_gpu_memory", []
    if len(available) < count:
        return "insufficient_gpu", []
    available.sort(key=lambda d: (_free_memory(d), d["memory_total_mb"], d["uuid"]))
    return None, [d["id"] for d in available[:count]]


def rank(task: Row, workers: list[Row], policy: str) -> tuple[Row, tuple[float, ...] | None]:
    """Return the decision and the winning lexicographic score for explanation."""
    policy = policy.removeprefix("mini-")
    if policy not in {"binpack", "spread"}:
        raise ValueError("unsupported Mini placement policy")
    rejected: dict[str, str] = {}
    candidates: list[tuple[tuple[float, ...], str, list[str]]] = []
    for worker in workers:
        devices = nvidia_devices(worker)
        reason, selected = _evaluate(task, worker, devices)
        if reason:
            rejected[worker["id"]] = reason
            continue

        cpu = (worker["reserved_cpu_millicores"] + task["cpu_millicores"]) / max(
            1, worker["cpu_allocatable_millicores"]
        )
        memory = (worker["reserved_memory_mb"] + task["memory_mb"]) / max(
            1, worker["memory_allocatable_mb"]
        )
        gpu = (
            (sum(d["allocated"] for d in devices) + task["gpu_count"]) / len(devices)
            if devices
            else 0.0
        )
        dominant = max(cpu, memory, gpu)
        scarce = 1.0 if task["gpu_count"] == 0 and devices else 0.0
        score: tuple[float, ...] = (
            (dominant, scarce, float(worker["running_tasks"]))
            if policy == "spread"
            else (scarce, -dominant, -cpu, -memory)
        )
        candidates.append((score, worker["id"], selected))

    if not candidates:
        return {"worker_id": None, "gpu_device_ids": [], "rejected": rejected}, None
    score, worker_id, selected = min(candidates)
    return {"worker_id": worker_id, "gpu_device_ids": selected, "rejected": rejected}, score


def choose(task: Row, workers: list[Row], policy: str) -> Row:
    """Choose without mutating task or worker reservations."""
    return rank(task, workers, policy)[0]
