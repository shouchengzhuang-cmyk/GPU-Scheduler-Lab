"""Validate Mini snapshots without importing a Mini client or database driver."""

from __future__ import annotations

from datetime import datetime

from gpu_scheduler_lab.integrations import (
    CONTRACT_V1_VERSION,
    CONTRACT_V2_VERSION,
    import_mini_ai_cloud_export,
)
from gpu_scheduler_lab.integrations.mini_ai_cloud import ISO_8601_TIMESTAMP
from gpu_scheduler_lab.orbit.validation import (
    MAX_JOBS,
    Row,
    array,
    digest,
    fields,
    integer,
    mapping,
    number,
    text,
)

V3 = "mini-ai-cloud.gpu-scheduler-lab/v3"
RUNTIMES = {"fake", "docker", "kubernetes"}
TASK_STATES = {
    "pending",
    "queued",
    "scheduling",
    "assigned",
    "preparing",
    "pulling",
    "starting",
    "running",
    "preempting",
    "preempted",
    "stopping",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "retrying",
}


def _unique(row: Row, path: str, seen: set[str], key: str = "id") -> None:
    value = text(row.get(key), f"{path}.{key}")
    if value in seen:
        raise ValueError(f"{path}.{key} must be globally unique in its collection")
    seen.add(value)


def _timestamp(value: object, path: str) -> None:
    stamp = text(value, path)
    if not ISO_8601_TIMESTAMP.fullmatch(stamp) or datetime.fromisoformat(stamp).tzinfo is None:
        raise ValueError(f"{path} requires an ISO-8601 timestamp with timezone")


def _labels(value: object, path: str) -> None:
    for key, label in mapping(value, path).items():
        text(key, path)
        if label != "":
            text(label, path, 256)


def _rules(value: object, path: str) -> None:
    for item in array(value, path, 128):
        rule = mapping(item, path)
        fields(rule, path, set(), {"key", "effect", "value"})
        _labels(rule, path)
        if "key" in rule:
            text(rule["key"], f"{path}.key")
        if rule.get("effect", "NoSchedule") not in ("NoSchedule", "PreferNoSchedule", "NoExecute"):
            raise ValueError(f"{path} contains an unsupported effect")


def _device(device: Row, path: str, source: str) -> None:
    fields(
        device,
        path,
        {
            "id",
            "uuid",
            "vendor",
            "kind",
            "model",
            "memory_total_mb",
            "health",
            "healthy",
            "allocated",
            "fake",
        },
        {"memory_free_mb"},
    )
    if (device["vendor"], device["kind"]) not in (("nvidia", "gpu"), ("huawei-ascend", "npu")):
        raise ValueError(f"{path} requires a supported vendor/kind pair")
    for key in ("model", "health"):
        text(device[key], f"{path}.{key}")
    for key in ("allocated", "healthy", "fake"):
        if not isinstance(device[key], bool):
            raise ValueError(f"{path}.{key} must be a boolean")
    if device["healthy"] != (device["health"] == "healthy"):
        raise ValueError(f"{path} contains inconsistent health flags")
    if source == "MINI" and device["fake"]:
        raise ValueError("physical Mini snapshots cannot contain fake devices")
    if source == "FAKE_RUNTIME" and not device["fake"]:
        raise ValueError("fake Mini snapshots must explicitly mark every fake device")
    total = integer(device["memory_total_mb"], f"{path}.memory_total_mb", 1)
    if device.get("memory_free_mb") is not None:
        integer(device["memory_free_mb"], f"{path}.memory_free_mb", 0, total)


def _workers(snapshot: Row) -> None:
    worker_ids: set[str] = set()
    device_ids: set[str] = set()
    uuids: set[str] = set()
    for i, raw in enumerate(array(snapshot["workers"], "workers", 512)):
        path = f"workers[{i}]"
        worker = mapping(raw, path)
        fields(
            worker,
            path,
            {
                "id",
                "status",
                "overcommitted",
                "runtime_types",
                "concurrency",
                "running_tasks",
                "cpu_allocatable_millicores",
                "reserved_cpu_millicores",
                "memory_allocatable_mb",
                "reserved_memory_mb",
                "labels",
                "taints",
                "topology",
                "gpu_devices",
            },
        )
        _unique(worker, path, worker_ids)
        if worker["status"] not in ("online", "offline", "draining"):
            raise ValueError(f"{path}.status is unsupported")
        if not isinstance(worker["overcommitted"], bool):
            raise ValueError(f"{path}.overcommitted must be a boolean")
        runtimes = array(worker["runtime_types"], f"{path}.runtime_types", len(RUNTIMES))
        if any(not isinstance(r, str) or r not in RUNTIMES for r in runtimes) or len(
            runtimes
        ) != len(set(runtimes)):
            raise ValueError(f"{path}.runtime_types must contain unique supported runtimes")
        integer(worker["concurrency"], f"{path}.concurrency", 1)
        for key in (
            "running_tasks",
            "cpu_allocatable_millicores",
            "reserved_cpu_millicores",
            "memory_allocatable_mb",
            "reserved_memory_mb",
        ):
            integer(worker[key], f"{path}.{key}")
        _labels(worker["labels"], f"{path}.labels")
        _labels(worker["topology"], f"{path}.topology")
        _rules(worker["taints"], f"{path}.taints")
        for j, raw_device in enumerate(array(worker["gpu_devices"], f"{path}.gpu_devices", 8192)):
            dp = f"{path}.gpu_devices[{j}]"
            device = mapping(raw_device, dp)
            _unique(device, dp, device_ids)
            _unique(device, dp, uuids, "uuid")
            _device(device, dp, snapshot["source"])
    if len(device_ids) > 8192:
        raise ValueError("snapshot exceeds the device limit")


def _tasks(snapshot: Row) -> None:
    seen: set[str] = set()
    for i, raw in enumerate(array(snapshot["tasks"], "tasks", 4096)):
        path = f"tasks[{i}]"
        task = mapping(raw, path)
        fields(
            task,
            path,
            {
                "id",
                "project_id",
                "status",
                "runtime_type",
                "cpu_millicores",
                "memory_mb",
                "gpu_count",
                "gpu_memory_mb",
                "labels",
                "tolerations",
                "priority",
                "queue_order",
                "arrival_time",
                "duration_seconds",
                "duration_source",
                "timeout_seconds",
            },
            {"gpu_model", "queued_at"},
        )
        _unique(task, path, seen)
        if text(task["status"], f"{path}.status") not in TASK_STATES:
            raise ValueError(f"{path}.status is unsupported")
        if text(task["runtime_type"], f"{path}.runtime_type") not in RUNTIMES:
            raise ValueError(f"{path}.runtime_type is unsupported")
        if snapshot["source"] == "MINI" and task["runtime_type"] == "fake":
            raise ValueError("physical Mini snapshots cannot contain fake tasks")
        text(task["project_id"], f"{path}.project_id")
        text(task["duration_source"], f"{path}.duration_source")
        if task.get("gpu_model") is not None:
            text(task["gpu_model"], f"{path}.gpu_model")
        if task.get("queued_at") is not None:
            _timestamp(task["queued_at"], f"{path}.queued_at")
        _labels(task["labels"], f"{path}.labels")
        _rules(task["tolerations"], f"{path}.tolerations")
        for key in ("cpu_millicores", "memory_mb"):
            integer(task[key], f"{path}.{key}", 1)
        for key in ("gpu_count", "gpu_memory_mb", "queue_order"):
            integer(task[key], f"{path}.{key}")
        integer(task["priority"], f"{path}.priority", 0, 100)
        number(task["arrival_time"], f"{path}.arrival_time")
        for key in ("duration_seconds", "timeout_seconds"):
            number(task[key], f"{path}.{key}", positive=True)


def _legacy(snapshot: Row) -> Row:
    workers = array(snapshot.get("workers"), "workers", 512)
    array(snapshot.get("tasks"), "tasks", MAX_JOBS)
    if (
        sum(
            len(array(mapping(w, "worker").get("gpu_devices"), "gpu_devices", 256)) for w in workers
        )
        > 4096
    ):
        raise ValueError("snapshot exceeds the device limit")
    scenario = import_mini_ai_cloud_export(snapshot)
    for job in scenario.jobs:
        number(job.arrival_time, "legacy relative arrival")
        number(job.duration, "legacy duration", positive=True)
    metadata = scenario.metadata
    quality = {
        "missing": ["live reservations and CPU constraints unavailable"],
        "filtered": [
            f"{name}={count}" for name, count in metadata.items() if name.endswith("_filtered")
        ],
        "approximations": [
            "Legacy duration may be a timeout budget or a 60-second default.",
            "Legacy scheduling and placement are research projections only.",
        ],
    }
    return {
        "valid": True,
        "contract_version": snapshot["contract_version"],
        "digest": digest(snapshot),
        "quality": quality,
        "unknown_fields_ignored": metadata["unknown_fields_ignored"],
    }


def validate_snapshot(payload: object) -> Row:
    snapshot = mapping(payload, "snapshot")
    version = snapshot.get("contract_version")
    if version in (CONTRACT_V1_VERSION, CONTRACT_V2_VERSION):
        return _legacy(snapshot)
    if version != V3:
        raise ValueError("unsupported snapshot contract_version")
    fields(
        snapshot,
        "snapshot",
        {
            "contract_version",
            "snapshot_id",
            "captured_at",
            "producer",
            "source",
            "digest",
            "policy",
            "workers",
            "tasks",
            "quality",
        },
    )
    computed = digest({k: v for k, v in snapshot.items() if k != "digest"})
    if snapshot["digest"] != computed:
        raise ValueError("snapshot digest mismatch")
    text(snapshot["snapshot_id"], "snapshot_id")
    text(snapshot["producer"], "producer", 256)
    if snapshot["source"] not in ("MINI", "FAKE_RUNTIME", "HISTORICAL", "SYNTHETIC"):
        raise ValueError("unsupported snapshot source")
    _timestamp(snapshot["captured_at"], "captured_at")
    policy = mapping(snapshot["policy"], "policy")
    fields(policy, "policy", {"policy", "version", "mode"}, {"aging_interval_seconds"})
    if policy["policy"] not in ("binpack", "spread"):
        raise ValueError("unsupported snapshot policy")
    integer(policy["version"], "policy.version")
    if "aging_interval_seconds" in policy:
        integer(policy["aging_interval_seconds"], "policy.aging_interval_seconds", 1)
    if policy["mode"] not in ("global", "pull"):
        raise ValueError("unsupported snapshot policy mode")
    quality = mapping(snapshot["quality"], "quality")
    fields(quality, "quality", {"missing", "filtered", "approximations"})
    for key, items in quality.items():
        for item in array(items, f"quality.{key}", MAX_JOBS):
            text(item, f"quality.{key}", 1024)
    _workers(snapshot)
    _tasks(snapshot)
    if snapshot["source"] in ("MINI", "FAKE_RUNTIME"):
        projects = {task["project_id"] for task in snapshot["tasks"]}
        if len(projects) > 1:
            raise ValueError("a Mini snapshot must be scoped to a single project")
    queued = sum(t["status"] == "queued" for t in snapshot["tasks"])
    if queued * len(snapshot["workers"]) > 262_144:
        raise ValueError("snapshot exceeds the queued task/worker pair limit")
    return {"valid": True, "contract_version": version, "digest": computed, "quality": quality}
