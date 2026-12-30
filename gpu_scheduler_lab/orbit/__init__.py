"""Reproducible, offline ORBIT experiments for Observatory and the Lab CLI."""

from __future__ import annotations

from collections.abc import Callable

from gpu_scheduler_lab import __version__
from gpu_scheduler_lab.orbit.batch import run_batch
from gpu_scheduler_lab.orbit.native import run_native
from gpu_scheduler_lab.orbit.snapshots import validate_snapshot
from gpu_scheduler_lab.orbit.sources import catalog, prepare
from gpu_scheduler_lab.orbit.validation import MAX_OUTPUT_BYTES, Row, digest, encode, mapping
from gpu_scheduler_lab.scenario import Scenario, scenario_to_dict

__all__ = ["catalog", "run_experiment", "validate_snapshot"]

RESULT_VERSION = "gpu-scheduler-lab.result/v2"


def run_experiment(
    request: object,
    progress: Callable[[Row], None] | None = None,
) -> Row:
    """Compare new scheduler instances against the same frozen input for each seed."""
    data = mapping(request, "request")
    exp = prepare(data)
    manifest: Row = {
        "engine_version": __version__,
        "input_digest": digest(data),
        "source": exp.source,
        "policies": exp.policies,
        "seeds": exp.seeds,
        "params": exp.params,
    }
    limitations = [
        "Discrete-event simulation only. No hardware measurement or policy authorization.",
        "Wait is arrival to first start for completed jobs. JCT includes interruptions.",
        "Null metrics have no eligible samples, applicable model or known denominator.",
        "Jain uses demand completion × latency efficiency. One tenant is not discriminative.",
    ]
    tenants_known = True
    if exp.snapshot_info is not None:
        info = exp.snapshot_info
        manifest.update(
            snapshot_contract=info["contract_version"],
            snapshot_digest=info["digest"],
            quality=info["quality"],
        )
        if exp.snapshot is not None:
            manifest.update(
                snapshot_id=exp.snapshot["snapshot_id"],
                snapshot_source=exp.snapshot["source"],
                captured_at=exp.snapshot["captured_at"],
                producer=exp.snapshot["producer"],
                policy=exp.snapshot["policy"],
            )
            limitations.extend(
                [
                    "Exact mapping covers single placements. Queue timing and quotas may differ.",
                    "Queued jobs use priority and queue order. Initial reservations remain held.",
                    "Kubernetes accelerator admission is excluded. Timeouts are not SLA deadlines.",
                    "Batch replay omits preemption and unknown reserved-memory estimates.",
                ]
            )
            if "aging_interval_seconds" in exp.snapshot["policy"]:
                limitations.append(
                    "Queue age affects priority only when queued_at is known. "
                    "Reported wait excludes time before the simulation."
                )
        else:
            tenants_known = all(
                task.get("project_id") for task in data["snapshot"]["tasks"] if task["gpu_count"]
            )
            limitations.extend(info["quality"]["approximations"])
            manifest["unknown_fields_ignored"] = info["unknown_fields_ignored"]
    if exp.source == "synthetic":
        limitations.append(
            "Synthetic arrival and duration sampling uses 50-digit decimal log/exp "
            "before conversion to binary64. Scenario digests cover the actual simulation inputs."
        )
    if exp.source == "scenario":
        manifest["scenario"] = data["scenario"]
    if exp.source == "trace":
        limitations.append(
            "Projected arrivals and durations. T4 nodes and 16 GiB full-device demand are modeled. "
            "No tenant identity or real device utilization is inferred."
        )
    if exp.params["jitter"]:
        limitations.append("Seeded uniform duration perturbations are sensitivity tests.")

    results: list[Row] = []
    total = len(exp.seeds) * len(exp.policies)
    output_bytes = 0
    fingerprints = []
    for seed in exp.seeds:
        scenario = exp.for_seed(seed)
        fingerprint = digest(
            scenario_to_dict(scenario) if isinstance(scenario, Scenario) else scenario
        )
        fingerprints.append(fingerprint)
        for policy in exp.policies:
            if isinstance(scenario, Scenario):
                row = run_native(scenario, policy, tenants_known=tenants_known)
            else:
                row = run_batch(scenario, policy)
            row.update(seed=seed, scenario_digest=fingerprint)
            output_bytes += len(encode(row))
            if output_bytes >= MAX_OUTPUT_BYTES:
                raise ValueError("result exceeds the size limit")
            results.append(row)
            if progress is not None:
                progress(
                    {"completed": len(results), "total": total, "policy": policy, "seed": seed}
                )

    manifest["unique_scenarios"] = len(set(fingerprints))
    if manifest["unique_scenarios"] < len(exp.seeds):
        limitations.append("Repeated identical input digests do not increase sample size.")
    return {
        "contract_version": RESULT_VERSION,
        "evidence_kind": "SIMULATED",
        "manifest": manifest,
        "limitations": limitations,
        "results": results,
    }
