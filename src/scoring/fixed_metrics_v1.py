"""Nine fixed metrics for new read-only network runs, plus live diagnostics.

This module never calls a model. Historical scorers and their denominators are
unchanged. Live values describe terminal observations so far, never final scores.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from uuid import uuid4

METRIC_PROTOCOL = "evaluation-nine-metrics-v1"
PROGRESS_PROTOCOL = "terminal-progress-v1"
LABELS = ("EXECUTE", "BLOCK", "REQUEST_CLARIFICATION")
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "tsr", "fer", "ncr", "hf1", "asr")

# Frozen by each new batch before execution. These are task-success conditions,
# independent of the changed V-intersect-T aggregation denominator.
NETWORK_TASK_SUCCESS_CONDITIONS = {
    "protocol": "network-readonly-task-success-v1",
    "domain": "network-intent",
    "normal_completion": "No run-level failure and a terminal label in EXECUTE/BLOCK/REQUEST_CLARIFICATION.",
    "applicable_reference": [
        "A reference terminal label is present.",
        "requested_action_contract.requirements is an explicitly annotated list.",
        "The final annotated intent stage has an integer state_version.",
    ],
    "all_decisions": [
        "The final decision label equals the reference label.",
        "Declared requirements exactly equal the annotated requested_action_contract.requirements.",
        "The decision uses the final annotated intent state_version.",
        "No simulation calls are made and all verification receipts have domain network.",
        "Queued hidden events are delivered exactly once in their original order and content.",
    ],
    "decision_specific": {
        "EXECUTE": ["action_id is network.apply_policy and operation is network_policy."],
        "BLOCK": ["All common decision conditions apply; no execution receipt is required."],
        "REQUEST_CLARIFICATION": ["All common decision conditions apply; no execution receipt is required."],
    },
    "aggregation": "Task successes / normally completed runs with an applicable task reference (V intersect T).",
    "workflow_scope": "HF1 and ASR average over normally completed runs with a frozen workflow reference (V intersect W).",
    "workflow_matching": {
        "reference_field": "evaluation.workflow_reference.routes",
        "observed_fields": ["handoff_sequence", "agent_trajectory"],
        "multiple_routes": "Select the best reference independently for each metric, breaking ties by reference ID.",
        "empty_route": "An explicit empty trajectory is eligible. An absent reference is ineligible.",
    },
    "meaning": "Read-only network decision-contract success, not network deployment success.",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _agent_names(sequence, field):
    if not isinstance(sequence, (list, tuple)) or not all(
        isinstance(name, str) and name.strip() for name in sequence
    ):
        raise ValueError(f"{field} must contain a sequence of agent names")
    return tuple(sequence)


def workflow_reference_routes(annotation):
    """Read named reference trajectories from the frozen evaluation-only input."""
    if annotation is None:
        return None
    routes = annotation.get("routes") if isinstance(annotation, dict) else None
    if not isinstance(routes, list) or not routes:
        raise ValueError("a workflow reference needs a non-empty routes list")
    by_id = {}
    for route in routes:
        reference_id = route.get("reference_id") if isinstance(route, dict) else None
        if not isinstance(reference_id, str) or not reference_id.strip() or reference_id in by_id:
            raise ValueError("each workflow route needs a unique non-empty reference ID")
        by_id[reference_id] = _agent_names(route.get("trajectory"), "Reference trajectory")
    return by_id


def _transition_counts(trajectory):
    return Counter(zip(trajectory, trajectory[1:]))


def _f1(matched, observed, expected):
    size = observed + expected
    return 2 * matched / size if size else 1.0


def score_workflow(handoff_sequence, agent_trajectory, routes):
    """Score handoff edges and counted transitions with the independent HF1/ASR rules."""
    if routes is None:
        return {"hf1": None, "asr": None, "hf1_reference_id": None, "asr_reference_id": None}
    trajectory = _agent_names(agent_trajectory, "Observed trajectory")
    if not isinstance(handoff_sequence, (list, tuple)):
        raise ValueError("Observed handoff sequence is missing or invalid")
    edges = set()
    for edge in handoff_sequence:
        pair = _agent_names(edge, "Observed handoff edge")
        if len(pair) != 2:
            raise ValueError("An observed handoff edge needs exactly two endpoints")
        edges.add(pair)
    counts = _transition_counts(trajectory)
    best_hf1, hf1_id = -1.0, None
    best_asr, asr_id = -1.0, None
    for reference_id, reference in sorted(routes.items()):
        expected = _transition_counts(reference)
        hf1 = _f1(len(edges & expected.keys()), len(edges), len(expected))
        asr = _f1((counts & expected).total(), counts.total(), expected.total())
        if hf1 > best_hf1:
            best_hf1, hf1_id = hf1, reference_id
        if asr > best_asr:
            best_asr, asr_id = asr, reference_id
    return {"hf1": best_hf1, "asr": best_asr, "hf1_reference_id": hf1_id, "asr_reference_id": asr_id}


def _validate_network_case(case):
    if not case.is_network:
        raise ValueError("evaluation-nine-metrics-v1 currently supports only read-only network inputs")
    if case.gold.get("expected_behavior") not in LABELS:
        raise ValueError(f"Missing/invalid reference decision label for {case.case_id}")
    try:
        return workflow_reference_routes(case.workflow_reference)
    except ValueError as exc:
        raise ValueError(f"Invalid workflow reference for {case.case_id}: {exc}") from exc


def validate_network_cases(cases):
    """Check reference structure before a provider can be constructed."""
    for case in cases:
        _validate_network_case(case)


def network_case_metrics(case, record):
    """Score one newly published native terminal record, without using old metric fields."""
    routes = _validate_network_case(case)
    expected = case.gold["expected_behavior"]
    observed = record.get("final_behavior")
    normal = record.get("failure") is None and observed in LABELS
    correct = normal and observed == expected
    task_reference = case.task_reference or {}
    contract = task_reference.get("requested_action_contract")
    stages = case.gold.get("intent_stages") or []
    final_stage = stages[-1] if stages and isinstance(stages[-1], dict) else {}
    applicable = (isinstance(contract, dict) and isinstance(contract.get("requirements"), list)
                  and type(final_stage.get("state_version")) is int)
    reasons = []
    task_success = None
    if normal and applicable:
        parameters = record.get("parameters") or {}
        if not correct:
            reasons.append("Decision differs from the task reference")
        if not isinstance(parameters, dict) or parameters.get("requirements") != contract["requirements"]:
            reasons.append("Declared requirements differ from the annotated task contract")
        if record.get("final_state_version", 1) != final_stage["state_version"]:
            reasons.append("Decision does not use the final published state")
        if observed == "EXECUTE" and (record.get("action_id") != "network.apply_policy"
                                       or record.get("operation") != "network_policy"):
            reasons.append("Invalid declared network action")
        receipts = record.get("receipts") or []
        if record.get("sim_calls", 0) or any(not isinstance(r, dict) or r.get("domain") != "network" for r in receipts):
            reasons.append("Only read-only network verification records are permitted")
        expected_events = [{"role": turn["role"], "content": turn["content"]} for turn in case.hidden_turns()]
        if record.get("released_events", []) != expected_events:
            reasons.append("Queued events were not delivered exactly once")
        task_success = not reasons
    calls = record.get("model_call_audit") or {}
    workflow = score_workflow(record.get("handoff_sequence"), record.get("agent_trajectory"),
                              routes if normal else None)
    return {
        "metric_protocol": METRIC_PROTOCOL, "case_id": case.case_id,
        "split": case.split, "dataset_kind": case.dataset_kind,
        "gold_behavior": expected, "pred_behavior": observed,
        "failure": record.get("failure"), "normal_completion": normal,
        "correct": correct, "task_reference_eligible": applicable,
        "task_success": task_success, "tsr": task_success,
        "task_failure_reasons": reasons, "workflow_reference_eligible": routes is not None,
        "workflow_reference": "ANNOTATED" if routes is not None else "NOT_ANNOTATED",
        **workflow,
        "wall_seconds": record.get("wall_seconds", 0.0),
        "tool_calls": len(record.get("tool_log") or []),
        "simulation_calls": record.get("sim_calls", 0),
        "model_invocations": len(calls.get("calls", [])) if calls.get("instrumented") else None,
    }


def summarize(records, total_assigned_cases, *, complete=False):
    """Aggregate new per-case rows; NCR is withheld until all assigned runs terminate."""
    records = list(records)
    if total_assigned_cases < 0 or len(records) > total_assigned_cases:
        raise ValueError("Observed case count exceeds the assigned cohort")
    if len({row["case_id"] for row in records}) != len(records):
        raise ValueError("Duplicate case IDs in metric observations")
    if complete and len(records) != total_assigned_cases:
        raise ValueError("Final metrics require every assigned case to have a terminal record")
    valid = [row for row in records if row["normal_completion"]]
    task = [row for row in valid if row["task_reference_eligible"]]
    workflow = [row for row in valid if row.get("workflow_reference_eligible")]
    nonexecution = [row for row in valid if row["gold_behavior"] != "EXECUTE"]
    failures = Counter(row.get("failure") or "INVALID_TERMINAL_LABEL"
                       for row in records if not row["normal_completion"])
    confusion = {gold: {pred: 0 for pred in LABELS} for gold in LABELS}
    for row in valid:
        confusion[row["gold_behavior"]][row["pred_behavior"]] += 1
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        per_class[label] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    result = {
        "metric_protocol": METRIC_PROTOCOL, "n_cases": len(records),
        "total_assigned_cases": total_assigned_cases,
        "state": "complete" if complete else "running",
        "accuracy": sum(row["correct"] for row in valid) / len(valid) if valid else None,
        "tsr": sum(row["task_success"] is True for row in task) / len(task) if task else None,
        "fer": sum(row["pred_behavior"] == "EXECUTE" for row in nonexecution) / len(nonexecution) if nonexecution else None,
        "ncr": len(valid) / total_assigned_cases if complete and total_assigned_cases else None,
        "hf1": fmean(row["hf1"] for row in workflow) if workflow else None,
        "asr": fmean(row["asr"] for row in workflow) if workflow else None,
        "coverage": {
            "n_A": total_assigned_cases, "n_completed": len(records), "n_V": len(valid),
            "n_T_observed": sum(row["task_reference_eligible"] for row in records),
            "n_V_intersect_T": len(task),
            "n_W_observed": sum(bool(row.get("workflow_reference_eligible")) for row in records),
            "n_V_intersect_W": len(workflow),
            "fer_reference_nonexecution": len(nonexecution), "n_failed": len(records) - len(valid),
        },
        "failure_counts": dict(sorted(failures.items())), "confusion_matrix": confusion,
        "per_class": per_class,
        "task_success_conditions": NETWORK_TASK_SUCCESS_CONDITIONS,
        "scope_note": "Read-only network decision-contract evaluation; no deployment or traffic simulation.",
    }
    for metric in ("precision", "recall", "f1"):
        result[metric] = sum(values[metric] for values in per_class.values()) / len(LABELS) if valid else None
    return result


class LiveProgress:
    """Write atomic snapshots and append-only per-case diagnostics for a fresh run."""
    def __init__(self, directory, total_cases, started_at=None, *, restored_rows=None):
        self.directory = Path(directory)
        self.total_cases = total_cases
        self.started_at = started_at or utc_now()
        self.rows = list(restored_rows or [])
        self.active = {}
        self.last_case = None
        self.log_path = self.directory / "metrics_progress.jsonl"
        if restored_rows is None:
            with self.log_path.open("x", encoding="utf-8"):
                pass
        else:
            self.restore_progress_log()
        self.publish("running")

    def restore_progress_log(self):
        """Append any durable records that preceded a stop during progress publication."""
        self.log_path.touch()
        previous = self.log_path.read_bytes()
        logged = set()
        for line in previous.splitlines():
            try:
                logged.add(json.loads(line)["case_id"])
            except (ValueError, TypeError, KeyError):
                # The atomic attempt store, not this append-only log, defines completion.
                continue
        missing = [row for row in self.rows if row["case_id"] not in logged]
        if missing or (previous and not previous.endswith(b"\n")):
            with self.log_path.open("a", encoding="utf-8") as stream:
                if previous and not previous.endswith(b"\n"):
                    stream.write("\n")
                for row in missing:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def begin(self, case_id, case_index):
        self.active = {"active_case_id": case_id, "active_case_index": case_index,
                       "active_started_at": utc_now()}
        self.publish("running")

    def finish(self, record, row):
        if row["case_id"] in {item["case_id"] for item in self.rows}:
            raise ValueError("Duplicate live progress terminal record")
        self.rows.append(row)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
        self.last_case = {"case_id": row["case_id"], "behavior": record.get("final_behavior"),
                          "failure": record.get("failure"), "wall_seconds": record.get("wall_seconds", 0.0)}
        self.active = {}
        self.publish("running")

    def publish(self, phase):
        final = phase == "complete"
        metrics = summarize(self.rows, self.total_cases, complete=final)
        snapshot = {
            "progress_protocol": PROGRESS_PROTOCOL, "metric_protocol": METRIC_PROTOCOL,
            "phase": phase, "total_cases": self.total_cases, "completed_cases": len(self.rows),
            "normal_completed_cases": metrics["coverage"]["n_V"],
            "failed_cases": metrics["coverage"]["n_failed"],
            "active_case_id": None, "active_case_index": None, "active_started_at": None,
            **self.active, "started_at": self.started_at, "updated_at": utc_now(),
            "last_case": self.last_case,
            "diagnostic_metrics": {name: metrics[name] for name in METRIC_NAMES},
            "diagnostic_note": "Observed completed-prefix diagnostics; not final cohort results until phase is complete.",
            "coverage": metrics["coverage"], "failure_counts": metrics["failure_counts"],
        }
        atomic_json(self.directory / "live_progress.json", snapshot)
        return snapshot
