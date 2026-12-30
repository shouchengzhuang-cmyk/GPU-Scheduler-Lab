"""Closed catalog of packaged scenarios and bounded, reproducible experiment inputs."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path

from gpu_scheduler_lab import __version__
from gpu_scheduler_lab.fleet.events import FleetEvent, FleetEventType
from gpu_scheduler_lab.integrations import import_mini_ai_cloud_export
from gpu_scheduler_lab.models.cluster import GPU, Cluster, Node
from gpu_scheduler_lab.models.job import Job
from gpu_scheduler_lab.models.topology import TopologyMode
from gpu_scheduler_lab.orbit.snapshots import V3, validate_snapshot
from gpu_scheduler_lab.orbit.validation import (
    MAX_BATCH_EVALUATIONS,
    MAX_EVENTS,
    MAX_INPUT_BYTES,
    MAX_JOBS,
    MAX_OUTPUT_BYTES,
    Row,
    array,
    encode,
    fields,
    integer,
    mapping,
    number,
    text,
)
from gpu_scheduler_lab.scenario import Scenario, load_scenario
from gpu_scheduler_lab.workload import GeneratorConfig, generate_scenario

NATIVE = ("fifo", "binpack", "spread", "topology", "backfill", "preemptive")
MINI = ("mini-binpack", "mini-spread")
CATALOG = {
    "demo": ("课堂演示", NATIVE),
    "mixed": ("混合作业", NATIVE),
    "burst": ("突发到达", NATIVE),
    "fragmentation": ("高碎片", NATIVE),
    "heterogeneous-dual-stack": ("异构 GPU 与 NPU", ("prefer-nvidia", "prefer-ascend", "topology")),
    "topology": ("层级拓扑", ("spread", "topology")),
    "backfill": ("预留与回填", ("fifo", "backfill")),
    "preemption-cost": ("抢占与恢复开销", ("fifo", "preemptive")),
    "preemption-zero-cost": ("零开销抢占", ("fifo", "preemptive")),
    "multi-tenant-borrow-reclaim": (
        "多租户借用与回收",
        ("fairshare-no-borrow", "fairshare-borrow", "fairshare-reclaim"),
    ),
    "historical-fairshare": ("历史公平份额", ("drf", "historical-drf")),
    "elastic-gang": ("弹性 Gang", ("historical-drf",)),
    "fixed-gang-changing-capacity": ("固定 Gang 与容量变化", ("historical-drf",)),
    "stable-fleet": ("稳定节点池", ("historical-drf",)),
    "revocable-fleet": ("容量撤回与恢复", ("historical-drf",)),
}
MAX_TRIAL_JOBS = 50_000
TOPOLOGIES = ("any", "require_same_node", "require_same_rack")
PROFILES = ("mixed", "fragmentation", "burst", "backfill", "topology")


def catalog() -> Row:
    return {
        "engine_version": __version__,
        "scenarios": [
            {"id": key, "name": title, "policies": list(policies)}
            for key, (title, policies) in CATALOG.items()
        ],
        "native_policies": list(NATIVE),
        "mini_policies": list(MINI),
        "profiles": list(PROFILES),
        "topologies": list(TOPOLOGIES),
        "limits": {
            "jobs": MAX_JOBS,
            "trial_jobs": MAX_TRIAL_JOBS,
            "native_events_per_trial": MAX_EVENTS,
            "batch_evaluations_per_trial": MAX_BATCH_EVALUATIONS,
            "input_bytes": MAX_INPUT_BYTES,
            "output_bytes": MAX_OUTPUT_BYTES,
        },
    }


def _params(source: str, raw: Row) -> Row:
    params: Row = {"jitter": 0.0}
    if source in ("trace", "synthetic"):
        params.update(
            nodes=4,
            gpus_per_node=4,
            topology="any",
            fault_node=None,
            fault_at=0,
            recover_at=0,
        )
    if source == "synthetic":
        params.update(jobs=48, tenants=3, profile="mixed")
    fields(raw, "params", set(), set(params))
    params.update(raw)
    number(params["jitter"], "params.jitter", 0.5)
    if source == "synthetic":
        integer(params["jobs"], "params.jobs", 1, MAX_JOBS)
        integer(params["tenants"], "params.tenants", 1, 64)
        if params["profile"] not in PROFILES:
            raise ValueError("unsupported workload profile")
    if source in ("trace", "synthetic"):
        n = integer(params["nodes"], "params.nodes", 1, 128)
        integer(params["gpus_per_node"], "params.gpus_per_node", 1, 16)
        if params["topology"] not in TOPOLOGIES:
            raise ValueError("unsupported topology")
        at = number(params["fault_at"], "params.fault_at")
        recover = number(params["recover_at"], "params.recover_at")
        if params["fault_node"] is not None:
            if params["fault_node"] not in [f"node-{i:03d}" for i in range(n)]:
                raise ValueError("fault_node must name a generated node")
            if recover <= at:
                raise ValueError("recover_at must be later than fault_at")
        elif at or recover:
            raise ValueError("fault and recovery times require fault_node")
    return params


def _trace(rows: object, params: Row) -> Scenario:
    nodes = []
    for i in range(params["nodes"]):
        name = f"node-{i:03d}"
        nodes.append(
            Node(
                id=name,
                topology={"zone": f"zone-{i // 20:02d}", "rack": f"rack-{i // 5:02d}"},
                gpus=[
                    GPU(f"{name}-gpu-{g}", name, 16, "T4") for g in range(params["gpus_per_node"])
                ],
            )
        )
    jobs = []
    ids: set[str] = set()
    for i, value in enumerate(array(rows, "trace", MAX_JOBS, nonempty=True)):
        path = f"trace[{i}]"
        row = mapping(value, path)
        fields(row, path, {"id", "arrival_time", "duration_seconds", "gpu_count"})
        job_id = text(row["id"], f"{path}.id")
        if job_id in ids:
            raise ValueError(f"{path}.id is a duplicate")
        ids.add(job_id)
        jobs.append(
            Job(
                id=job_id,
                arrival_time=number(row["arrival_time"], f"{path}.arrival_time"),
                duration=number(row["duration_seconds"], f"{path}.duration_seconds", positive=True),
                gpu_count=integer(row["gpu_count"], f"{path}.gpu_count", 1, 4096),
                gpu_memory_gb=16,
                gpu_model="T4",
                gang=row["gpu_count"] > 1,
            )
        )
    return Scenario(Cluster(nodes), jobs, metadata={"source": "projected-trace"})


def _synthetic(params: Row, seed: int) -> Scenario:
    n, per_node = params["nodes"], params["gpus_per_node"]
    capacity = n * per_node
    # Use requests that fit the declared topology even on a small classroom cluster.
    max_count = capacity
    if params["topology"] == "require_same_node":
        max_count = per_node
    elif params["topology"] == "require_same_rack":
        max_count = min(n, 5) * per_node
    weights = ((1, 55.0), (2, 25.0), (4, 15.0), (8, 5.0))
    counts = tuple((k, w) for k, w in weights if k <= max_count)
    profile = params["profile"]
    config = GeneratorConfig(
        job_count=params["jobs"],
        node_count=n,
        gpus_per_node=per_node,
        profile=profile,
        seed=seed,
        arrival_rate=capacity / 125,
        gpu_count_distribution=counts if profile == "mixed" or max_count < capacity else None,
        gpu_memory_distribution=((8.0, 1.0), (16.0, 2.0), (20.0, 1.0))
        if profile == "mixed"
        else None,
    )
    scenario = generate_scenario(config, portable_times=True)
    for i, job in enumerate(scenario.jobs):
        job.group = f"tenant-{i % params['tenants'] + 1:02d}"
    return scenario


def _preset(name: str) -> Scenario:
    directory = Path(__file__).resolve().parent / "scenarios"
    if not directory.is_dir():
        directory = Path(__file__).resolve().parents[2] / "scenarios"
    return load_scenario(directory / f"{name}.yaml")


@dataclass(slots=True)
class Experiment:
    source: str
    policies: list[str]
    seeds: list[int]
    params: Row
    snapshot: Row | None = None
    snapshot_info: Row | None = None
    native: Scenario | None = None

    def for_seed(self, seed: int) -> Scenario | Row:
        rng = random.Random(seed)
        jitter = self.params["jitter"]
        if self.snapshot is not None:
            if not jitter:
                return self.snapshot
            tasks = [
                {
                    **task,
                    "duration_seconds": task["duration_seconds"]
                    * rng.uniform(1 - jitter, 1 + jitter),
                }
                for task in self.snapshot["tasks"]
            ]
            return {**self.snapshot, "tasks": tasks}

        scenario = self.native.clone() if self.native is not None else _synthetic(self.params, seed)
        if self.source in ("trace", "synthetic"):
            mode = self.params["topology"]
            if mode != "any":
                for job in scenario.jobs:
                    job.topology_mode = TopologyMode(mode)
            node = self.params["fault_node"]
            if node is not None:
                scenario.fleet_events = (
                    FleetEvent(self.params["fault_at"], FleetEventType.NODE_FAIL, node),
                    FleetEvent(self.params["recover_at"], FleetEventType.NODE_RECOVER, node),
                )
        if jitter:
            scenario.jobs = [
                replace(job, duration=job.duration * rng.uniform(1 - jitter, 1 + jitter))
                for job in scenario.jobs
            ]
        return scenario


def prepare(request: object) -> Experiment:
    data = mapping(request, "request")
    if len(encode(data)) > MAX_INPUT_BYTES:
        raise ValueError("request exceeds the input size limit")
    source = text(data.get("source"), "source")
    if source not in {"snapshot", "synthetic", "scenario", "trace"}:
        raise ValueError("unsupported source")
    required = {"source", "policies", "seeds"}
    if source != "synthetic":
        required.add(source)
    fields(data, "request", required, {"params"})
    params = _params(source, mapping(data.get("params", {}), "params"))
    seeds = [
        integer(s, "seed", 0, 2**31 - 1) for s in array(data["seeds"], "seeds", 8, nonempty=True)
    ]
    policies = [text(p, "policy") for p in array(data["policies"], "policies", 8, nonempty=True)]
    if len(set(policies)) != len(policies) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds and policies must be unique")
    exp = Experiment(source, policies, seeds, params)
    allowed: tuple[str, ...] = NATIVE
    if source == "snapshot":
        info = exp.snapshot_info = validate_snapshot(data["snapshot"])
        if info["contract_version"] == V3:
            exp.snapshot = data["snapshot"]
            allowed = MINI
        else:
            exp.native = import_mini_ai_cloud_export(data["snapshot"])
    elif source == "scenario":
        name = text(data["scenario"], "scenario")
        if name not in CATALOG:
            raise ValueError("unknown packaged scenario")
        allowed = CATALOG[name][1]
        exp.native = _preset(name)
    elif source == "trace":
        exp.native = _trace(data["trace"], params)
    if not set(policies) <= set(allowed):
        raise ValueError("policy is incompatible with this input")
    if len(allowed) > 1 and len(policies) < 2:
        raise ValueError("select at least two policies for comparison")
    if exp.snapshot is not None:
        jobs = len(exp.snapshot["tasks"])
    elif exp.native is not None:
        jobs = len(exp.native.jobs)
    else:
        jobs = params["jobs"]
    if jobs * len(seeds) * len(policies) > MAX_TRIAL_JOBS:
        raise ValueError("experiment exceeds the trial job limit")
    if not jobs:
        raise ValueError("no jobs to simulate")
    return exp
