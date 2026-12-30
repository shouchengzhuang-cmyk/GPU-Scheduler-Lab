from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gpu_scheduler_lab.orbit import run_experiment, validate_snapshot
from gpu_scheduler_lab.orbit.placement import choose
from gpu_scheduler_lab.orbit.validation import Row, digest


def _fixture(version: str = "v3") -> Row:
    path = Path(f"tests/fixtures/mini_ai_cloud/{version}-golden.json")
    return cast(Row, json.loads(path.read_text(encoding="utf-8")))


def _seal(snapshot: Row) -> Row:
    snapshot["digest"] = digest({k: v for k, v in snapshot.items() if k != "digest"})
    return snapshot


def _request(snapshot: Row) -> Row:
    return {
        "source": "snapshot",
        "snapshot": snapshot,
        "policies": ["mini-binpack", "mini-spread"],
        "seeds": [42],
    }


def test_legacy_normalized_times_must_fit_the_experiment_clock() -> None:
    snapshot = _fixture("v1")
    snapshot["tasks"][-1]["arrival_time"] = 1e30
    with pytest.raises(ValueError, match="legacy relative arrival"):
        validate_snapshot(snapshot)


def test_worker_evaluation_budget_stops_a_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gpu_scheduler_lab.orbit.batch.MAX_BATCH_EVALUATIONS", 3)
    progress: list[Row] = []
    with pytest.raises(ValueError, match="evaluation limit"):
        run_experiment(_request(_fixture()), progress.append)
    assert not progress


def test_legacy_profiles_ids_and_memory_follow_the_schema() -> None:
    snapshot = _fixture("v2")
    task = snapshot["tasks"][0]
    del task["runtime_profile"]
    with pytest.raises(ValueError, match="runtime_profile is required"):
        validate_snapshot(snapshot)
    task["runtime_profile"] = None
    task.update(gpu_count=0, gpu_memory_mb=0)
    with pytest.raises(ValueError, match="gpu_memory_mb"):
        validate_snapshot(snapshot)
    del task["gpu_memory_mb"]
    assert validate_snapshot(snapshot)["valid"]
    snapshot["workers"][0]["gpu_devices"][0]["device_uuid"] = 12
    with pytest.raises(ValueError, match="device_uuid"):
        validate_snapshot(snapshot)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_legacy_inputs_cannot_select_mini_policies(version: str) -> None:
    request = _request(_fixture(version))
    with pytest.raises(ValueError, match="incompatible"):
        run_experiment(request)
    request["policies"] = ["binpack", "spread"]
    out = run_experiment(request)
    assert out["manifest"]["snapshot_digest"] == digest(request["snapshot"])
    assert out["results"][0]["metrics"]["completed"] == 2
    assert all(r["mapping_fidelity"] == "lab_research_only" for r in out["results"])


def test_project_batch_uses_queue_order_and_whole_worker_allocations() -> None:
    snapshot = _fixture()
    original = deepcopy(snapshot)
    out = run_experiment(_request(snapshot))
    assert snapshot == original
    assert out["manifest"]["snapshot_digest"] == snapshot["digest"]
    pack, spread = out["results"]
    assert pack["scenario_digest"] == spread["scenario_digest"]
    assert pack["mapping_fidelity"] == "exact_mini_batch"
    assert [job["queue_order"] for job in pack["jobs"]] == [1, 2, 3]
    assert [job["nodes"] for job in pack["jobs"]] == [
        ["worker-0001"],
        ["worker-0001"],
        ["worker-0002"],
    ]
    assert pack["metrics"]["makespan"] == 4
    assert pack["metrics"]["utilization"] == 11 / 16
    assert pack["metrics"]["memory_waste"] == 0.5
    assert pack["metrics"]["sla_violation_rate"] is None
    assert spread["jobs"][2]["wait"] == 3
    assert spread["metrics"]["p95_wait"] == pytest.approx(2.7)
    assert spread["metrics"]["p99_wait"] == pytest.approx(2.94)
    assert spread["metrics"]["throughput"] == 3 / 5
    assert spread["metrics"]["utilization"] == 11 / 20
    assert spread["metrics"]["mean_jct"] == 4
    assert all(len(job["nodes"]) == 1 for job in spread["jobs"])


def _aging_snapshot() -> Row:
    snapshot = _fixture()
    snapshot["source"] = "SYNTHETIC"
    snapshot["workers"] = snapshot["workers"][:1]
    snapshot["workers"][0]["concurrency"] = 1
    snapshot["policy"]["aging_interval_seconds"] = 10
    for task in snapshot["tasks"]:
        task.update(queued_at=None, gpu_count=1)
    return snapshot


def test_existing_reservations_and_historical_queue_age_never_extend_simulated_wait() -> None:
    snapshot = _aging_snapshot()
    worker = snapshot["workers"][0]
    worker.update(concurrency=2, running_tasks=1)
    worker["gpu_devices"][0]["allocated"] = True
    running, older, recent = snapshot["tasks"]
    running.update(status="running", queued_at="2025-12-31T23:00:00Z")
    older.update(priority=70, queued_at="2025-12-31T23:59:35+00:00")
    recent.update(priority=90, queued_at="2025-12-31T23:59:59Z")
    out = run_experiment(_request(_seal(snapshot)))
    for row in out["results"]:
        assert row["excluded"]["not_queued"] == 1
        assert [j["wait"] for j in row["jobs"]] == [2, 0]
        assert row["metrics"]["makespan"] == 5
        assert row["metrics"]["mean_wait"] == 1

    # 89 + floor(25 / 10) now outranks a newly queued priority-90 task.
    older["priority"] = 89
    for row in run_experiment(_request(_seal(snapshot)))["results"]:
        assert [j["wait"] for j in row["jobs"]] == [0, 3]

    del snapshot["policy"]["aging_interval_seconds"]
    for row in run_experiment(_request(_seal(snapshot)))["results"]:
        assert [j["wait"] for j in row["jobs"]] == [2, 0]


def test_aging_recomputes_priority_at_release_and_breaks_ties_by_queue_order() -> None:
    snapshot = _aging_snapshot()
    blocker, older, newer = snapshot["tasks"]
    blocker["priority"] = 100
    older.update(priority=49, queued_at="2025-12-31T23:59:53Z")
    newer.update(priority=50, queued_at="2026-01-01T00:00:00Z")
    # At t=4 the older task reaches 50, making its lower queue order decisive.
    for row in run_experiment(_request(_seal(snapshot)))["results"]:
        assert [j["start"] for j in row["jobs"]] == [0, 4, 7]

    older.update(queued_at="2025-12-30T00:00:00Z")
    newer.update(arrival_time=12, queued_at=None)
    for row in run_experiment(_request(_seal(snapshot)))["results"]:
        # Aging is capped at 100. The first task retains its tie-break advantage.
        assert [j["start"] for j in row["jobs"]] == [0, 4, 12]
        assert row["jobs"][2]["wait"] == 0


@pytest.mark.parametrize("invalid", [True, 0, -2, 1.5, None])
def test_invalid_aging_interval_is_not_silently_ignored(invalid: object) -> None:
    snapshot = _aging_snapshot()
    snapshot["policy"]["aging_interval_seconds"] = invalid
    with pytest.raises(ValueError, match="aging_interval_seconds"):
        validate_snapshot(_seal(snapshot))


@pytest.mark.parametrize("invalid", [0, "2026-01-01T00:00:00", "2026-02-29T00:00:00Z"])
def test_invalid_queue_timestamp_is_not_silently_ignored(invalid: object) -> None:
    snapshot = _aging_snapshot()
    snapshot["tasks"][0]["queued_at"] = invalid
    with pytest.raises(ValueError, match="queued_at"):
        validate_snapshot(_seal(snapshot))


def test_replay_respects_running_reservations_and_excludes_vendor_admission() -> None:
    snapshot = _fixture()
    for worker in snapshot["workers"]:
        worker["running_tasks"] = 1
        worker["gpu_devices"][0]["allocated"] = True
    snapshot["tasks"][0]["status"] = "running"
    snapshot["tasks"][1]["runtime_type"] = "kubernetes"
    out = run_experiment(_request(_seal(snapshot)))
    for row in out["results"]:
        assert row["excluded"] == {"not_queued": 1, "kubernetes_accelerator_admission": 1}
        assert row["metrics"]["submitted"] == 1
        assert row["metrics"]["completed"] == 0
        assert row["metrics"]["mean_wait"] is None
        assert row["metrics"]["memory_waste"] is None
        assert row["jobs"][0]["nodes"] == []
        assert set(row["jobs"][0]["rejected"].values()) == {"insufficient_gpu_memory"}


def test_cpu_only_snapshot_never_creates_synthetic_accelerators() -> None:
    snapshot = _fixture()
    for worker in snapshot["workers"]:
        worker["gpu_devices"] = []
        worker["concurrency"] = 1
    for task in snapshot["tasks"]:
        task.update(gpu_count=0, gpu_memory_mb=0)
    for row in run_experiment(_request(_seal(snapshot)))["results"]:
        assert row["metrics"]["completed"] == 3
        assert row["metrics"]["utilization"] is None
        assert row["metrics"]["fragmentation"] is None
        assert row["jobs"][2]["start"] == 3
        assert not any(j["gpu_device_ids"] for j in row["jobs"])


def test_checkpoint_labels_offline_and_best_fit_order() -> None:
    snapshot = _fixture()
    task = snapshot["tasks"][0]
    first, second = snapshot["workers"]
    first["status"] = "offline"
    second["taints"] = [{"key": "research", "value": "yes"}]
    workers = [first, second]
    result = choose(task, workers, "binpack")
    assert result["worker_id"] is None
    assert result["rejected"] == {
        first["id"]: "worker_not_online",
        second["id"]: "taint_not_tolerated",
    }
    task["tolerations"] = [{"key": "research"}]
    task["labels"] = {"zone": "zone-1"}
    assert choose(task, workers, "binpack")["rejected"][second["id"]] == "label_mismatch"
    second["labels"] = task["labels"]
    gpu0, gpu1 = second["gpu_devices"]
    gpu0["memory_free_mb"] = None
    gpu1["memory_free_mb"] = 8192
    assert choose(task, workers, "spread")["gpu_device_ids"] == [gpu1["id"]]
    gpu1.update(vendor="huawei-ascend", kind="npu")
    assert choose(task, workers, "spread")["gpu_device_ids"] == [gpu0["id"]]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("healthy", False),
        ("memory_free_mb", 20000),
        ("vendor", "huawei-ascend"),
        ("fake", False),
        ("allocated", 1),
        ("uuid", "device-000002"),
        ("id", "device-000002"),
    ],
)
def test_invalid_device_state_fails_even_after_resealing(field: str, value: Any) -> None:
    snapshot = _fixture()
    snapshot["workers"][0]["gpu_devices"][0][field] = value
    with pytest.raises(ValueError, match="workers|fake"):
        validate_snapshot(_seal(snapshot))


def test_single_project_snapshot_rejects_mixed_projects_and_ambiguous_capture_time() -> None:
    snapshot = _fixture()
    snapshot["captured_at"] = "20260101T000000+0100"
    with pytest.raises(ValueError, match="captured_at"):
        validate_snapshot(_seal(snapshot))
    snapshot["captured_at"] = "2026-01-01T00:00:00+01:00"
    snapshot["tasks"][0]["project_id"] = "project-0002"
    with pytest.raises(ValueError, match="single project"):
        validate_snapshot(_seal(snapshot))
    snapshot["source"] = "SYNTHETIC"
    assert validate_snapshot(_seal(snapshot))["valid"]


def test_snapshot_provenance_and_content_cannot_be_silently_changed() -> None:
    snapshot = _fixture()
    snapshot["source"] = "MINI"
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_snapshot(snapshot)
    with pytest.raises(ValueError, match="fake devices"):
        validate_snapshot(_seal(snapshot))
    snapshot["source"] = "HISTORICAL"
    rows = run_experiment(_request(_seal(snapshot)))["results"]
    assert {r["mapping_fidelity"] for r in rows} == {"lab_research_only"}
    snapshot["captured_at"] = "2026-01-01T00:00:00"
    with pytest.raises(ValueError, match="timezone"):
        validate_snapshot(_seal(snapshot))
    snapshot["contract_version"] = "mini-ai-cloud.gpu-scheduler-lab/v99"
    with pytest.raises(ValueError, match="contract_version"):
        validate_snapshot(_seal(snapshot))


@settings(max_examples=40, deadline=None)
@given(
    cpu=st.integers(0, 8000),
    allocated=st.lists(st.booleans(), min_size=4, max_size=4),
    count=st.integers(0, 3),
    policy=st.sampled_from(("binpack", "spread")),
)
def test_placement_is_order_independent_and_atomic(
    cpu: int,
    allocated: list[bool],
    count: int,
    policy: str,
) -> None:
    snapshot = _fixture()
    workers = snapshot["workers"]
    workers[0]["reserved_cpu_millicores"] = cpu
    task = snapshot["tasks"][0]
    task["gpu_count"] = count
    devices = [d for w in workers for d in w["gpu_devices"]]
    for device, busy in zip(devices, allocated, strict=True):
        device["allocated"] = busy
    before = deepcopy(snapshot)
    decision = choose(task, workers, policy)
    assert before == snapshot
    assert choose(task, workers[::-1], policy) == decision
    worker_id = decision["worker_id"]
    ids = decision["gpu_device_ids"]
    if worker_id is None:
        assert not ids and len(decision["rejected"]) == len(workers)
    else:
        worker = next(w for w in workers if w["id"] == worker_id)
        assert worker["reserved_cpu_millicores"] + task["cpu_millicores"] <= 8000
        assert len(set(ids)) == len(ids) == count
        assert set(ids) <= {d["id"] for d in worker["gpu_devices"] if not d["allocated"]}
