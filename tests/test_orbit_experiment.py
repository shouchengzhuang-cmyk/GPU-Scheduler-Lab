from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from gpu_scheduler_lab.orbit import RESULT_VERSION, catalog, run_experiment
from gpu_scheduler_lab.orbit.__main__ import main
from gpu_scheduler_lab.orbit.sources import CATALOG
from gpu_scheduler_lab.orbit.validation import Row, digest, encode


def _synthetic(**params: object) -> Row:
    return {
        "source": "synthetic",
        "params": params,
        "policies": ["binpack", "spread"],
        "seeds": [42, 43],
    }


def _preset(name: str) -> Row:
    return {
        "source": "scenario",
        "scenario": name,
        "policies": list(CATALOG[name][1]),
        "seeds": [42],
    }


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_catalog_runs_original_simulator_and_preserves_device_time(name: str) -> None:
    payload = run_experiment(_preset(name))
    assert payload["evidence_kind"] == "SIMULATED"
    assert payload["contract_version"] == RESULT_VERSION
    rows = payload["results"]
    assert len({row["scenario_digest"] for row in rows}) == 1
    for row in rows:
        assert row["mapping_fidelity"] == "lab_research_only"
        native = row["native_metrics"]
        metrics = row["metrics"]
        assert metrics["completed"] == native["completed_jobs"]
        assert metrics["p95_wait"] == native["p95_waiting_time"]
        assert metrics["utilization"] == pytest.approx(native["average_gpu_utilization"])
        assert metrics["fragmentation"] == pytest.approx(native["gpu_count_fragmentation"])
        assert metrics["memory_waste"] == pytest.approx(native["gpu_memory_fragmentation"])
        segments = [seg for job in row["jobs"] for seg in job["segments"]]
        occupied = sum((s["end"] - s["start"]) * s["gpu_count"] for s in segments)
        assert occupied == pytest.approx(native["busy_gpu_time"])
        assert all(0 <= p["used"] <= p["capacity"] for p in row["timeline"])
        assert sum(t["completed"] for t in row["tenants"]) == metrics["completed"]


def test_native_event_limit_stops_a_trial_without_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gpu_scheduler_lab.orbit.native.MAX_EVENTS", 4)
    progress: list[Row] = []
    with pytest.raises(ValueError, match="event limit"):
        run_experiment(_synthetic(jobs=4), progress.append)
    assert not progress


def test_trace_rejects_positive_duration_that_cannot_advance_the_clock() -> None:
    req = {
        "source": "trace",
        "policies": ["binpack", "spread"],
        "seeds": [42],
        "trace": [{"id": "one", "arrival_time": 1, "duration_seconds": 1e-24, "gpu_count": 1}],
    }
    with pytest.raises(ValueError, match="clock resolution"):
        run_experiment(req)


def test_preemption_checkpoint_restart_and_fleet_release_have_separate_intervals() -> None:
    _, paid = run_experiment(_preset("preemption-cost"))["results"]
    assert paid["metrics"]["preemptions"] == 1
    assert paid["metrics"]["recovery_cost"] == 160
    assert any(len(job["segments"]) == 2 for job in paid["jobs"])
    fleet = run_experiment(_preset("revocable-fleet"))["results"][0]
    assert fleet["metrics"]["recovery_cost"] == 1
    assert {"node": "spot", "start": 3, "end": 8, "used": 0, "capacity": 0} in fleet["timeline"]
    assert fleet["native_metrics"]["jobs_affected_by_capacity_loss"] == 1


def test_replay_interruption_and_recovery_keep_arrivals_and_demand() -> None:
    request: Row = {
        "source": "trace",
        "policies": ["binpack", "spread"],
        "seeds": [12, 13],
        "trace": [{"id": "job", "arrival_time": 0, "duration_seconds": 4, "gpu_count": 2}],
        "params": {
            "nodes": 2,
            "gpus_per_node": 1,
            "fault_node": "node-000",
            "fault_at": 1,
            "recover_at": 3,
        },
    }
    result = run_experiment(request)
    assert result["manifest"]["unique_scenarios"] == 1
    assert any("sample size" in note for note in result["limitations"])
    for row in result["results"]:
        assert row["metrics"]["makespan"] == 6
        assert row["metrics"]["jain_fairness"] is None
        assert row["metrics"]["sla_violation_rate"] is None
        assert row["metrics"]["utilization"] == pytest.approx(8 / 10)
        assert len(row["jobs"][0]["segments"]) == 4
        assert {"NODE_FAIL", "NODE_RECOVER", "JOB_PREEMPT", "JOB_RESUME"} <= {
            item["event"] for item in row["trace"]
        }
    request["params"]["topology"] = "require_same_node"
    blocked = run_experiment(request)
    for row in blocked["results"]:
        assert row["metrics"]["completed"] == 0
        assert row["metrics"]["mean_wait"] is None
        assert row["metrics"]["mean_jct"] is None
        assert row["metrics"]["throughput"] is None


def test_multi_seed_progress_fairness_and_reproducibility() -> None:
    request = _synthetic(jobs=12, nodes=3, tenants=3)
    original = deepcopy(request)
    calls: list[Row] = []
    out = run_experiment(request, progress=calls.append)
    assert out == run_experiment(request)
    assert request == original
    assert out["manifest"]["input_digest"] == digest(request)
    assert out["manifest"]["unique_scenarios"] == 2
    assert [c["completed"] for c in calls] == [1, 2, 3, 4]
    assert calls[-1] == {"completed": 4, "total": 4, "policy": "spread", "seed": 43}
    for a, b in (out["results"][:2], out["results"][2:]):
        assert a["scenario_digest"] == b["scenario_digest"]
        assert a["seed"] == b["seed"]
        assert len(a["tenants"]) == len(b["tenants"]) == 3
        assert 0 < a["metrics"]["jain_fairness"] <= 1
        assert [(j["id"], j["arrival"], j["duration"]) for j in a["jobs"]] == [
            (j["id"], j["arrival"], j["duration"]) for j in b["jobs"]
        ]
    reverse = run_experiment({**request, "policies": list(reversed(request["policies"]))})
    assert reverse["results"][0] == out["results"][1]


def test_synthetic_scenario_is_portable_without_rounding_the_simulation_inputs() -> None:
    # With native libm, the 25th job at seed 42 had different durations on Windows and Linux.
    request = {**_synthetic(nodes=3, gpus_per_node=4, jobs=36, tenants=3), "seeds": [42]}
    rows = run_experiment(request)["results"]
    for row in rows:
        assert row["scenario_digest"] == (
            "e57650a70dd58dcf2e03c75150771fb7a4eb70ec4483039c671e24ab13d195bf"
        )
        sample = next(job for job in row["jobs"] if job["id"] == "mixed-00024")
        assert sample["duration"] == 15.19183461792192


def test_jitter_changes_only_duration_and_each_pair_reuses_its_sample() -> None:
    request = {**_preset("mixed"), "seeds": [11, 23], "policies": ["binpack", "spread"]}
    fixed = run_experiment(request)
    assert fixed["manifest"]["unique_scenarios"] == 1
    varied = run_experiment({**request, "params": {"jitter": 0.2}})
    assert varied["manifest"]["unique_scenarios"] == 2
    for a, b in (varied["results"][:2], varied["results"][2:]):
        for original, left, right in zip(
            fixed["results"][0]["jobs"], a["jobs"], b["jobs"], strict=True
        ):
            assert left["arrival"] == original["arrival"] == right["arrival"]
            assert left["duration"] == right["duration"]
            assert 0.8 <= left["duration"] / original["duration"] <= 1.2


@pytest.mark.parametrize(
    "override",
    [
        {"source": "private"},
        {"seeds": [True]},
        {"seeds": []},
        {"seeds": [8, 8]},
        {"seeds": [-1]},
        {"seeds": [2**31]},
        {"policies": ["fifo", "fifo"]},
        {"policies": ["mini-binpack", "spread"]},
        {"policies": ["fifo"]},
        {"scenario": "../demo"},
        {"source": "scenario", "scenario": "../demo"},
        {"params": {"config_path": "../any"}},
        {"params": {"jobs": 10001}},
        {"params": {"jobs": 10000}, "seeds": [1, 2, 3]},
        {"params": {"nodes": 0}},
        {"params": {"topology": "unsupported"}},
        {"params": {"jitter": float("inf")}},
        {"params": {"jitter": 0.50001}},
        {"params": {"recover_at": 3}},
        {"params": {"fault_node": "node-999"}},
        {"params": {"fault_node": "node-000", "fault_at": 2}},
        {"source": "trace", "trace": []},
    ],
)
def test_invalid_experiments_fail_before_progress(override: Row) -> None:
    calls: list[Row] = []
    with pytest.raises(ValueError):
        run_experiment({**_synthetic(), **override}, progress=calls.append)
    assert calls == []


def test_cli_roundtrip_and_atomic_error_handling(tmp_path: Path) -> None:
    request, output = tmp_path / "input file.json", tmp_path / "result file.json"
    request.write_bytes(encode(_synthetic(jobs=4)))
    command = [
        sys.executable,
        "-m",
        "gpu_scheduler_lab.orbit",
        "--input",
        str(request),
        "--output",
        str(output),
    ]
    done = subprocess.run(command, capture_output=True, timeout=30, check=True)
    assert json.loads(done.stdout.splitlines()[-1])["completed"] == 4
    assert not done.stderr
    expected = output.read_bytes()
    assert json.loads(expected) == run_experiment(_synthetic(jobs=4))
    request.write_text('{"source":"synthetic","source":"trace"}', encoding="utf-8")
    failure = subprocess.run(command, capture_output=True, timeout=30, check=False)
    assert failure.returncode == 2
    assert "duplicate" in json.loads(failure.stdout)["error"]["message"]
    assert output.read_bytes() == expected
    assert set(tmp_path.iterdir()) == {request, output}


def test_cli_catalog_validation_and_bounded_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert main(["--catalog"]) == 0
    assert json.loads(capsys.readouterr().out) == catalog()
    fixture = "tests/fixtures/mini_ai_cloud/v3-golden.json"
    assert main(["--validate-snapshot", fixture]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    assert main(["--input", fixture, "--output", fixture]) == 2
    assert "distinct" in json.loads(capsys.readouterr().out)["error"]["message"]
    request = tmp_path / "payload"
    request.write_bytes(b"\xff")
    assert main(["--validate-snapshot", str(request)]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_json"
    monkeypatch.setattr("gpu_scheduler_lab.orbit.__main__.MAX_INPUT_BYTES", 10)
    assert main(["--validate-snapshot", fixture]) == 2
    assert "size limit" in json.loads(capsys.readouterr().out)["error"]["message"]
