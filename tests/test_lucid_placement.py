"""Two requests, three workers. The second request makes the first choice observable."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from gpu_scheduler_lab.orbit import run_experiment
from gpu_scheduler_lab.orbit.placement import rank
from gpu_scheduler_lab.orbit.validation import Row, digest


def classroom_snapshot() -> Row:
    fixture = Path(__file__).parent / "fixtures/mini_ai_cloud/v3-golden.json"
    snapshot: Row = json.loads(fixture.read_text(encoding="utf-8"))
    snapshot["source"] = "SYNTHETIC"
    # 故意复用 v3 格式。背景占用在仿真结束前不归还，只有 J1 和 J2 进入事件队列。
    base = snapshot["workers"][0]
    workers = []
    for name, used in (("A", 0), ("B", 2), ("C", 4)):
        worker = dict(
            base,
            id=name,
            labels={"node": name},
            runtime_types=["docker"],
            running_tasks=int(used > 0),
            reserved_cpu_millicores=1000 if used else 0,
            memory_allocatable_mb=8192,
            reserved_memory_mb=1024 if used else 0,
        )
        worker["gpu_devices"] = [
            dict(
                base["gpu_devices"][0],
                id=f"{name}-{i}",
                uuid=f"GPU-{name}-{i}",
                model="LUCID-16",
                allocated=i < used,
            )
            for i in range(4)
        ]
        workers.append(worker)
    snapshot["workers"] = workers
    first = dict(
        snapshot["tasks"][0],
        id="J1",
        runtime_type="docker",
        cpu_millicores=1000,
        memory_mb=1024,
        gpu_count=2,
        gpu_memory_mb=0,
        duration_seconds=3,
        priority=80,
    )
    second = dict(first, id="J2", gpu_count=4, queue_order=2, duration_seconds=2, priority=70)
    snapshot["tasks"] = [first, second]
    snapshot["digest"] = digest({k: v for k, v in snapshot.items() if k != "digest"})
    return snapshot


@pytest.mark.parametrize(
    ("policy", "node", "score", "wait"),
    [
        ("mini-spread", "A", (0.5, 0.0, 0.0), 3),
        ("mini-binpack", "B", (0.0, -1.0, -0.25, -0.25), 0),
    ],
)
def test_keep_one_worker_whole(policy: str, node: str, score: tuple[float, ...], wait: int) -> None:
    snapshot = classroom_snapshot()
    original = deepcopy(snapshot)
    choice, key = rank(snapshot["tasks"][0], snapshot["workers"], policy)
    assert choice["worker_id"] == node
    assert choice["rejected"] == {"C": "insufficient_gpu"}
    assert key == score
    assert snapshot == original

    # 只算 rank 两次会错误地复用同一张空卡。run_experiment 负责扣账和按时归还。
    out = run_experiment(
        {
            "source": "snapshot",
            "snapshot": snapshot,
            "policies": ["mini-spread", "mini-binpack"],
            "seeds": [42],
        }
    )
    result = next(row for row in out["results"] if row["policy"] == policy)
    first, second = result["jobs"]
    assert first["nodes"] == [node] and first["score"] == list(score)
    assert second["nodes"] == ["A"] and second["wait"] == wait
    assert second["end"] == wait + 2
    assert result["mapping_fidelity"] == "lab_research_only"
    assert snapshot == original


def test_more_free_cards_can_lose_under_spread() -> None:
    snapshot = classroom_snapshot()
    workers = snapshot["workers"]
    workers[0]["reserved_memory_mb"] = 7168
    task = dict(snapshot["tasks"][0], gpu_count=1)
    # A 的内存放后恰好满，B 的主导占比仅为 3/4。
    choice, key = rank(task, workers, "mini-spread")
    assert choice["worker_id"] == "B"
    assert key == (0.75, 0.0, 1.0)
