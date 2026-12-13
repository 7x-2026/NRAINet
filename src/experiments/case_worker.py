"""Internal experiment worker. Prepare and start batches through the experiment launcher."""
from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from language_models.chat_client import load_llm
from language_models.profiles import DEFAULT_PROFILES, MODES, load_config as resolve_config
from network.cases import load_cases
from network.workflow.component_setup import (
    DISPATCH_H27, JOINT_EVIDENCE_35, SCIC_V2, build_hooks, condition_name, scic_options, validate_implementations,
)
from network.workflow.scripted_replay import build_network_replay
from network.workflow.case_runner import CaseResult, run_case
from experiments.run_integrity import (AttemptStore, failure_record, freeze_run,
                                  run_identity, select_cases)
from scoring.network_metrics import network_case_metrics
from scoring.fixed_metrics_v1 import (
    METRIC_PROTOCOL, METRIC_NAMES, NETWORK_TASK_SUCCESS_CONDITIONS,
    LiveProgress, summarize,
    validate_network_cases,
)


def get_args():
    parser = argparse.ArgumentParser(
        description="EraINet network-intent experiment worker."
    )
    parser.add_argument("--input", required=True, help="merged cases.jsonl path")
    parser.add_argument("--output", required=True, help="empty output directory")
    parser.add_argument("--config", default="config/runtime.ini")
    parser.add_argument("--config-llm", default=str(DEFAULT_PROFILES))
    parser.add_argument("--llm-mode", choices=MODES)
    for flag in ("h1", "h2", "h3"):
        parser.add_argument(f"--{flag}", choices=["on", "off"], default="off")
    parser.add_argument("--intent-impl", choices=("sira", SCIC_V2), default="sira",
                        help="Baseline passthrough or SCIC v2")
    parser.add_argument("--intent-repair-limit", type=int, choices=[0], default=0,
                        help="SCIC uses 0")
    parser.add_argument("--intent-interface", choices=["legacy", "compiled-v3"],
                        help="legacy for SIRA; compiled-v3 for SCIC")
    parser.add_argument("--intent-consistency", choices=["off"], default="off",
                        help="SCIC uses off")
    parser.add_argument("--member-transport", choices=["default", "shared-v3"], default="default")
    parser.add_argument("--h2-impl", choices=("original", DISPATCH_H27), default="original")
    parser.add_argument("--h3-impl", choices=("original", JOINT_EVIDENCE_35), default="original")
    parser.add_argument("--minimal-network-format-v2", action="store_true",
                        help="Use the minimal network JSON interface v2")
    parser.add_argument("--h2-max-semantic-calls", type=int, choices=[1, 2], default=2,
                        help="Research H2 semantic call cap per audit")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--case-index", type=int, nargs="*", default=None)
    parser.add_argument("--sample", type=int, default=-1,
                        help="randomly sample N cases from the input (seeded)")
    parser.add_argument("--seed", type=int, default=20260828,
                        help="sampling seed for --sample")
    parser.add_argument("--mock", action="store_true",
                        help="offline replay validation with scripted models")
    parser.add_argument("--simulated-user", choices=["off"], default="off", help=argparse.SUPPRESS)
    parser.add_argument("--release-policy", default=None,
                        choices=["on_first_engagement", "disabled"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split", choices=["test", "dev", "all"], default="test")
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--max-attempts", type=int, choices=[1], default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--evaluation-protocol", choices=[METRIC_PROTOCOL], default=METRIC_PROTOCOL)
    parser.add_argument("--live-progress", action="store_true",
                        help="Publish completed-prefix diagnostics")
    return parser.parse_args()


def load_config(path: str, llm_path: str, mode=None) -> configparser.ConfigParser:
    return resolve_config(path, llm_path, mode)


def _sha256_of_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _code_hashes(root: Path) -> dict:
    hashes = {}
    for p in sorted((root / "src").rglob("*.py")):
        hashes[p.relative_to(root).as_posix()] = _sha256_of_file(str(p))
    return hashes


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> int:
    args = get_args()
    from language_models.endpoint_lease import provider_lease
    config = load_config(args.config, args.config_llm, args.llm_mode)
    with provider_lease(config, mock=args.mock):
        return _main(args, config=config)


def _main(args, *, config=None) -> int:
    live_progress_enabled = getattr(args, "live_progress", False)
    if live_progress_enabled and args.workers != 1:
        raise ValueError("Live per-case progress currently requires one worker per group")
    if args.simulated_user != "off":
        raise ValueError("Use the original visible dialogue for the current experiment")
    out_dir = Path(args.output)
    if out_dir.exists() and not args.resume:
        print(f"error: output directory {out_dir} already exists; "
              "pass --resume to continue it", file=sys.stderr)
        return 2

    if config is None:
        config = load_config(args.config, args.config_llm, args.llm_mode) if getattr(args, "llm_mode", None) else (
            load_config(args.config, args.config_llm))
    run_cfg = config["RUN"] if config.has_section("RUN") else {}
    recursion_limit = int(run_cfg.get("recursion_limit", 30))
    release_policy = args.release_policy or run_cfg.get(
        "release_policy", "on_first_engagement"
    )
    h1 = args.h1 == "on"
    h2 = args.h2 == "on"
    h3 = args.h3 == "on"
    h3_impl = getattr(args, "h3_impl", "original")
    minimal_network_format_v2 = getattr(args, "minimal_network_format_v2", False)
    condition = condition_name(h1, h2, h3)
    validate_implementations(h1, h2, h3, args.intent_impl, args.h2_impl, h3_impl)
    if condition not in ("B000", "B100", "B010", "B001", "B111"):
        raise ValueError("Choose the baseline, a single component, or all three components")
    if condition != "B000" and not minimal_network_format_v2:
        raise ValueError("The current components require the minimal network format v2")
    if condition != "B000" and args.mock:
        raise ValueError("The current components require the original visible dialogue")
    h3_identity = {"h3_impl": h3_impl} if h3 else {}
    format_identity = {"minimal_network_format_v2": True} if minimal_network_format_v2 else {}
    h2_options = {"semantic_max_calls": args.h2_max_semantic_calls} if h2 else {}
    if not h1 and args.intent_interface not in (None, "legacy"):
        raise ValueError("Baseline passthrough requires the legacy interface")
    intent_options = {}
    if h1:
        intent_options = scic_options({
            "interface": args.intent_interface or "compiled-v3",
            "consistency_checks": args.intent_consistency == "on",
            "repair_limit": args.intent_repair_limit,
        })
    # Each case has its own component state.

    def make_hooks(model):
        return build_hooks(h1=h1, h2=h2, h3=h3, llm=model,
                           intent_impl=args.intent_impl, intent_options=intent_options,
                           member_transport=args.member_transport,
                           h2_impl=args.h2_impl, h2_options=h2_options, h3_impl=h3_impl)

    cases = select_cases(load_cases(args.input), args.split)
    if not args.mock and any(not case.runtime_policy for case in cases):
        raise ValueError("Use the released NetPolicyShift input with its runtime policy.")
    sampled_indices = None
    if args.case_index is not None:
        cases = [cases[i] for i in args.case_index]
        sampled_indices = list(args.case_index)
    if args.sample > 0:
        import random

        rng = random.Random(args.seed)
        all_cases = select_cases(load_cases(args.input), args.split)
        sampled_indices = sorted(rng.sample(range(len(all_cases)),
                                            min(args.sample, len(all_cases))))
        cases = [all_cases[i] for i in sampled_indices]
    if args.limit > 0:
        cases = cases[: args.limit]
        if sampled_indices is not None:
            sampled_indices = sampled_indices[: args.limit]

    cases = select_cases(cases, "all", args.require_reviewed)
    if (h2 or h3) and (release_policy == "disabled" or not all(case.has_staged_events for case in cases)):
        raise ValueError("H2.7 and H3.5 require staged network inputs with event release enabled")
    validate_network_cases(cases)
    identity = run_identity(cases, config, _code_hashes(Path(__file__).resolve().parents[2]),
                            constraint_annotations={},
                            input_sha256=_sha256_of_file(args.input), condition=condition,
                            mock=args.mock, split=args.split, require_reviewed=args.require_reviewed, release_policy=release_policy,
                            recursion_limit=recursion_limit, workers=args.workers,
                            simulated_user=args.simulated_user,
                            max_clarification_rounds=3,
                            max_attempts=args.max_attempts, retry_infrastructure=False,
                            intent_impl=args.intent_impl, intent_options=intent_options,
                            h2_impl=args.h2_impl, h2_options=h2_options,
                            member_transport=args.member_transport,
                            batch_parallel_groups=getattr(args, "batch_parallel_groups", 1),
                            **h3_identity,
                            **format_identity,
                            evaluation_protocol=METRIC_PROTOCOL,
                            task_success_conditions=NETWORK_TASK_SUCCESS_CONDITIONS,
                            live_progress=live_progress_enabled)
    out_dir.mkdir(parents=True, exist_ok=True)
    identity_hash = freeze_run(out_dir, identity)
    store = AttemptStore(out_dir, identity_hash, keep_unfinished=True)
    restored = {}
    if args.resume:
        for case in cases:
            record = store.restore_terminal("", case.case_id)
            if record is not None:
                restored[case.case_id] = record
    llm = None if args.mock or (args.resume and len(restored) == len(cases)) else load_llm(config)

    def execute(case, attempt) -> CaseResult:
        model = llm
        if args.mock:
            model = build_network_replay(case, shared_member_transport=args.member_transport == "shared-v3")
        hooks = make_hooks(model)
        try:
            return run_case(
                case, model, hooks,
                release_policy=release_policy,
                recursion_limit=recursion_limit,
                verbose=args.verbose,
                audit_dir=attempt / 'call_audit',
                minimal_network_format_v2=minimal_network_format_v2,
            )
        finally:
            if hasattr(hooks.h1, "audit_history"):
                _write_json(attempt / "intent_compiler_audit.json", hooks.h1.audit_history)
            if getattr(hooks.h1, "runtime_interface", None) is not None:
                _write_json(attempt / "compiled_interface_audit.json", hooks.h1.runtime_interface.events)
            if hasattr(hooks.h1, "plain_audit_history"):
                _write_json(attempt / "plain_intent_audit.json", hooks.h1.plain_audit_history)
            if hooks.response_adapter is not None:
                _write_json(attempt / "member_transport_audit.json", hooks.response_adapter.events)

    def process(case):
        if case.case_id in restored:
            return restored[case.case_id]
        if live_progress_state is not None:
            live_progress_state.begin(case.case_id, case_positions[case.case_id])
        attempt = store.begin("", case.case_id)
        if attempt is None:
            record = store.record("", case.case_id)
            if live_progress_state is not None:
                live_progress_state.finish(record, network_case_metrics(case, record))
            return record
        attempt_started = time.monotonic()
        store.started(attempt)
        try:
            result = execute(case, attempt)
            record = result.prediction_record()
            store.finish(attempt, record, result.raw_trajectory)
        except Exception as exc:
            record = failure_record(case.case_id, f"driver_error: {type(exc).__name__}: {exc}",
                                    time.monotonic() - attempt_started)
            store.finish(attempt, record)
        print(f"[{case.case_id}] behavior={record['final_behavior']} "
              f"failure={record['failure']} wall={record['wall_seconds']}s",
              flush=live_progress_enabled)
        if live_progress_state is not None:
            live_progress_state.finish(record, network_case_metrics(case, record))
        return record

    started = time.time()
    case_positions = {case.case_id: index for index, case in enumerate(cases, 1)}
    restored_rows = [network_case_metrics(case, restored[case.case_id])
                     for case in cases if case.case_id in restored] if args.resume and live_progress_enabled else None
    live_progress_state = (LiveProgress(out_dir, len(cases), datetime.fromtimestamp(started, timezone.utc).isoformat(),
                                       restored_rows=restored_rows)
                           if live_progress_enabled else None)
    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(process, cases))
    else:
        records = [process(c) for c in cases]

    if live_progress_state is not None:
        live_progress_state.publish("scoring")
    per_case = [network_case_metrics(case, record) for case, record in zip(cases, records)]

    with open(out_dir / "metrics_per_case.jsonl", "w", encoding="utf-8") as f:
        for row in per_case:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(per_case, len(cases), complete=True)
    if args.mock:
        summary["mock_note"] = "Label-aware scripted replay validates plumbing only."
    summary["attempt_accounting"] = store.stats("", cases)
    _write_json(out_dir / "metrics_summary.json", summary)

    config_snapshot = {s: dict(config.items(s)) for s in config.sections()}
    for _sec in config_snapshot.values():
        for _k in list(_sec):
            if "key" in _k.lower() and _sec[_k]:
                _sec[_k] = "***"
    manifest = {
        "run_identity_sha256": identity_hash,
        "run_name": out_dir.name,
        "condition": condition,
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "h2_impl": args.h2_impl,
        "h2_options": h2_options,
        "mock": bool(args.mock),
        "simulated_user": False,
        "config_llm_path": args.config_llm,
        "max_clarification_rounds": 0,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - started, 3),
        "input_path": os.path.abspath(args.input),
        "input_sha256": identity["input_sha256"],
        "n_cases": len(cases),
        "sample_seed": args.seed if args.sample > 0 else None,
        "sampled_indices": sampled_indices,
        "config": config_snapshot,
        "code_sha256": identity["code_sha256"],
        "release_policy": release_policy,
        "scope_note": "Network decisions with read-only verification.",
        "evaluation_protocol": METRIC_PROTOCOL,
        "task_success_conditions": NETWORK_TASK_SUCCESS_CONDITIONS,
        "live_progress": live_progress_enabled,
    }
    manifest.update(h3_identity)
    if not (out_dir / "manifest.json").exists():
        _write_json(out_dir / "manifest.json", manifest)
    _write_json(out_dir / "last_invocation.json", manifest)

    print(f"\n== {condition} summary over {summary['n_cases']} cases ==")
    print(" ".join(f"{name}={'N/A' if summary[name] is None else format(summary[name], '.4f')}"
                   for name in METRIC_NAMES if name not in ("hf1", "asr")), flush=True)
    if live_progress_state is not None:
        live_progress_state.publish("complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
