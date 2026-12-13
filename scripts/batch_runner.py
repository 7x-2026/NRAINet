#!/usr/bin/env python3
"""Prepare and execute a frozen nine-metric experiment with the retained modules."""
from __future__ import annotations

import argparse
import configparser
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from language_models.profiles import DEFAULT_PROFILES, MODES, extra_body, load_config, public_field, validate_mode
from network.workflow.component_setup import DISPATCH_H27, JOINT_EVIDENCE_35, SCIC_V2, scic_options, validate_implementations

PROTOCOL = "h2-five-configurable-model-parallel-100-report-v1"
CUSTOM_PROTOCOL = "tapay-nine-metric-batch-v1"
SLIM_PROTOCOL = "tapay-joint-v2-slim-batch-v1"
PROVIDER_PROTOCOL = "tapay-joint-v2-llm-providers-v1"
ERAINET_PROTOCOL = "erainet-netpolicyshift-v1"
BATCH_PROTOCOLS = {ERAINET_PROTOCOL, PROTOCOL, CUSTOM_PROTOCOL, SLIM_PROTOCOL, PROVIDER_PROTOCOL}
RESUME_LAYOUT = "native-in-place-v1"
EVALUATION_PROTOCOL = "evaluation-nine-metrics-v1"
PROGRESS_PROTOCOL = "terminal-progress-v1"
SOURCE_ROOT = "src"
WORKER_RELATIVE = "src/experiments/batch_worker.py"
RUNTIME_CONFIG_RELATIVE = "config/runtime.ini"
DISPLAY_RELATIVE = "experiments/protocols/terminal_progress.json"
GROUPS_RELATIVE = "config/experiment_groups.json"
DATASET_RELATIVE = "datasets/netpolicyshift/network_1000.jsonl"
CASE_COUNT = 100
INPUT_SHA256 = "13fb2f541caf7a0944b02afaf7710f6cdd6b308d24b7824597f1e2be30fb5d2f"
EVALUATION_RELATIVE = "experiments/protocols/evaluation_v1/protocol.json"
EVALUATION_SHA256 = "1a746d3dfe38579d8670854194d5af6f206b9e2f7d753626dc6167e9d443018a"
SAMPLING_MANIFEST_SHA256 = "b43ef73859a39b7b99d553a0838718f366390ed982f3f8259ee4ca982017fd78"
METRICS = ("accuracy", "precision", "recall", "f1", "tsr", "fer", "ncr", "hf1", "asr")
REPORT_METRICS = tuple(name for name in METRICS if name not in ("hf1", "asr"))
SHANGHAI = ZoneInfo("Asia/Shanghai")
# Definitions for reading batches frozen by the five-group launcher.
SCIC_V1 = "scope-compiler"
ARCHIVED_SCIC_IMPLEMENTATIONS = (SCIC_V1, SCIC_V2)
ARCHIVED_DISPATCHES = ("frontier-2.4", "frontier-2.5", "frontier-2.6", DISPATCH_H27)
ARCHIVED_JOINT_EVIDENCE = ("joint-evidence-3.1", "joint-evidence-3.2", "joint-evidence-3.3",
                           "joint-evidence-3.4", JOINT_EVIDENCE_35)
LEGACY_GROUPS = {
    "B_backbone": {"label": "纯骨干", "h1": "off", "h2": "off", "h2_impl": "original"},
    "B_ICAV": {"label": "骨干＋ICAV", "h1": "off", "h2": "on", "h2_impl": "icav"},
    "SCIC_core": {"label": "骨干＋SCIC", "h1": "on", "h2": "off", "h2_impl": "original"},
    "SCIC_DOVA": {"label": "骨干＋SCIC＋DOVA", "h1": "on", "h2": "on", "h2_impl": "dova"},
    "SCIC_ICAV": {"label": "骨干＋SCIC＋ICAV", "h1": "on", "h2": "on", "h2_impl": "icav"},
}
PAIRS = (("B_ICAV", "B_backbone"), ("SCIC_core", "B_backbone"),
         ("SCIC_DOVA", "SCIC_core"), ("SCIC_ICAV", "SCIC_core"),
         ("SCIC_DOVA", "SCIC_ICAV"))
FROZEN_FILES = {"input.jsonl", "config.ini", "protocol.json", "source_identity.json", "source_snapshot.tar",
                "evaluation_metrics_protocol.json", "task_success_conditions.json", "sampling_manifest.json",
                "display_protocol.json"}
TRANSPORT_GUARD = {"consecutive_error_limit": 10, "no_success_seconds": 300,
                   "auth_statuses": [401, 403], "action": "stop_all_preserve_records",
                   "terminal_failure_categories": ["PROVIDER_FAILURE", "INCOMPLETE"],
                   "terminal_unrecovered_transport": "stop_all_preserve_records"}


def now():
    return datetime.now(SHANGHAI).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    target = path if exclusive else path.with_name(path.name + ".tmp")
    with target.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    if not exclusive:
        target.replace(path)


def git(worktree, *args):
    return subprocess.check_output(["git", "-C", str(worktree), *args], text=True).strip()


def repository_root(worktree):
    return Path(worktree).resolve()


def current_groups(worktree):
    return json.loads((Path(worktree) / GROUPS_RELATIVE).read_text(encoding="utf-8"))


def source_identity(worktree):
    files = set((worktree / SOURCE_ROOT).rglob("*.py"))
    files.update(path for path in (worktree / "scripts").rglob("*")
                 if path.suffix in (".py", ".sh", ".command", ".mjs"))
    files.update(worktree / name for name in (GROUPS_RELATIVE, RUNTIME_CONFIG_RELATIVE, "requirements.txt",
                                              EVALUATION_RELATIVE, DISPLAY_RELATIVE))
    hashes = {p.relative_to(worktree).as_posix(): sha256(p.read_bytes()) for p in sorted(files) if p.is_file()}
    return {"worktree": str(worktree), "commit": git(worktree, "rev-parse", "HEAD"),
            "branch": git(worktree, "rev-parse", "--abbrev-ref", "HEAD"), "files": hashes,
            "source_sha256": sha256(json.dumps(hashes, sort_keys=True).encode()),
            "note": "Hashes include new source files; no private provider config is copied or hashed."}


def runtime_source_hashes(files):
    hashes = {name: digest for name, digest in files.items()
              if name.startswith((f"{SOURCE_ROOT}/", "model/")) and name.endswith(".py")}
    roots = {name.partition("/")[0] for name in hashes}
    if len(roots) != 1:
        raise ValueError("Frozen batch must record a single runtime source layout")
    return roots.pop(), hashes


def require_current_layout(source_root):
    if source_root != SOURCE_ROOT:
        raise ValueError("This batch uses an earlier source layout. Prepare a new batch to run current code.")


def merged_config(config_path, llm_path, mode=None):
    config = load_config(config_path, llm_path, mode, strict=True)
    if configured_ca := config.get("TRANSPORT", "ca_bundle", fallback=""):
        ca = Path(configured_ca)
        if not ca.is_absolute():
            config.set("TRANSPORT", "ca_bundle", str((Path(config_path).parent / ca).resolve()))
    return config


def public_config(config):
    public = {section: {key: value for key, value in config.items(section)
                       if public_field(key)}
              for section in config.sections()}
    # Credentials in a URL would otherwise escape key-name redaction.
    for section in public.values():
        for key, value in section.items():
            if key.lower() in ("base_url", "endpoint"):
                url = urlsplit(value)
                if url.username or url.password or url.query or url.fragment:
                    raise ValueError("Provider URL must not contain credentials or query secrets")
    return public


def validate_public(settings):
    llm, run = settings.get("LLM", {}), settings.get("RUN", {})
    bad = []
    if llm.get("provider", "").strip().lower() != "openai_compatible":
        bad.append("LLM.provider")
    if not llm.get("deployment_name", "").strip():
        bad.append("LLM.deployment_name")
    endpoint = llm.get("base_url", "").strip()
    try:
        url = urlsplit(endpoint)
        valid_endpoint = (url.scheme == "https" and bool(url.hostname)
                          and not any(char.isspace() for char in endpoint)
                          and url.username is None and url.password is None
                          and not url.query and not url.fragment)
        # Accessing port also validates its syntax and range without networking.
        url.port
    except ValueError:
        valid_endpoint = False
    if not valid_endpoint:
        bad.append("LLM.base_url")
    for name, default in (("temperature", "0"), ("request_timeout", "60")):
        try:
            number = float(llm.get(name, default))
            valid = math.isfinite(number) and (0 <= number <= 2 if name == "temperature" else number > 0)
        except (ValueError, TypeError):
            valid = False
        if not valid:
            bad.append("LLM." + name)
    try:
        if int(llm.get("request_retries", "5")) < 0:
            bad.append("LLM.request_retries")
    except (ValueError, TypeError):
        bad.append("LLM.request_retries")
    try:
        extra_body(llm)
    except (ValueError, TypeError):
        bad.append("LLM.extra_body")
    if run.get("recursion_limit") != "60":
        bad.append("RUN.recursion_limit")
    if bad:
        raise ValueError("Invalid current batch public settings: " + ", ".join(bad))
    validate_mode(llm)
    transport = settings.get("TRANSPORT", {})
    required_transport = {"enabled": "true", "trust_env": "false", "max_connections": "100",
        "max_keepalive_connections": "20", "keepalive_expiry": "5", "recycle_on_transport_error": "true"}
    bad = ["TRANSPORT." + key for key, value in required_transport.items() if transport.get(key) != value]
    ca_bundle = Path(transport.get("ca_bundle", ""))
    digest = transport.get("ca_bundle_sha256", "")
    if not ca_bundle.is_absolute() or not ca_bundle.is_file():
        bad.append("TRANSPORT.ca_bundle")
    elif len(digest) != 64 or sha256(ca_bundle.read_bytes()) != digest:
        bad.append("TRANSPORT.ca_bundle_sha256")
    if bad:
        raise ValueError("Unexpected frozen transport settings: " + ", ".join(bad))


def read_input(path, *, expected_sha=INPUT_SHA256, expected_count=CASE_COUNT):
    data = Path(path).read_bytes()
    if expected_sha is not None and sha256(data) != expected_sha:
        raise ValueError("Input differs from the frozen dataset")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = [row["case_id"] for row in rows]
    if any(not isinstance(i, str) or not i or Path(i).name != i or i in (".", "..") or "\\" in i for i in ids):
        raise ValueError("Unsafe case ID")
    if (not ids or len({i.casefold() for i in ids}) != len(ids)
            or expected_count is not None and len(ids) != expected_count):
        raise ValueError("Unexpected number of unique cases")
    return data, ids


def check_groups(groups, *, archive_protocol=None):
    if not isinstance(groups, dict) or not groups:
        raise ValueError("The group configuration must contain a nonempty object")
    if len({name.casefold() for name in groups}) != len(groups):
        raise ValueError("Group IDs must be unique across case-insensitive filesystems")
    for name, spec in groups.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name.casefold() == "logs":
            raise ValueError("Invalid group ID")
        if not isinstance(spec, dict) or not {"label", "h1", "h2", "h2_impl"} <= set(spec):
            raise ValueError(f"Missing group settings for {name}")
        format_keys = ("minimal_network_format_v2",)
        if archive_protocol:
            format_keys += ("shared_network_format", "minimal_network_format")
        options = {"label", "h1", "h2", "h3", "h2_impl", "h3_impl", "intent_impl", "intent_interface",
                   "intent_consistency", "intent_repair_limit", *format_keys}
        if (set(spec) - options or not isinstance(spec["label"], str) or not spec["label"].strip()
                or any(character in spec["label"] for character in "|\r\n")):
            raise ValueError(f"Invalid group settings for {name}")
        if any(spec.get(key, "off") not in ("on", "off") for key in ("h1", "h2", "h3", "intent_consistency")):
            raise ValueError(f"Invalid switch for {name}")
        if any(type(spec.get(key, False)) is not bool for key in format_keys):
            raise ValueError(f"Invalid network format setting for {name}")
        if sum(spec.get(key, False) for key in format_keys) > 1:
            raise ValueError(f"Conflicting network format settings for {name}")
        if archive_protocol:
            validate_archived_group(name, spec, historical=archive_protocol in {PROTOCOL, CUSTOM_PROTOCOL})
        else:
            validate_current_group(name, spec)
    return groups


def validate_current_group(name, spec):
    h1, h2, h3 = (spec.get(flag) == "on" for flag in ("h1", "h2", "h3"))
    implementation, interface, consistency, repair = group_intent(spec)
    try:
        validate_implementations(h1, h2, h3, implementation, spec["h2_impl"], spec.get("h3_impl", "original"))
        if sum((h1, h2, h3)) == 2:
            raise ValueError("Choose the baseline, a single component, or all three components")
        if any((h1, h2, h3)) and not spec.get("minimal_network_format_v2"):
            raise ValueError("The current components require the minimal network format v2")
        if type(repair) is not int:
            raise ValueError("Intent repair limit must be an integer")
        if h1:
            scic_options({"interface": interface, "consistency_checks": consistency == "on", "repair_limit": repair})
        elif (interface, consistency, repair) != ("legacy", "off", 0):
            raise ValueError("Baseline passthrough requires the legacy intent settings")
    except ValueError as error:
        raise ValueError(f"Invalid current group {name}: {error}") from error


def validate_archived_group(name, spec, *, historical):
    """Validate frozen metadata without selecting any archived runtime implementation."""
    h2 = spec["h2_impl"]
    h2_implementations = (("original", "dova", "icav") if historical
                          else ("original", "icav", "frontier", "frontier-2.2", "frontier-2.3", *ARCHIVED_DISPATCHES))
    if h2 not in h2_implementations or h2 != "original" and spec["h2"] != "on":
        raise ValueError(f"Invalid H2 setting for {name}")
    h3 = spec.get("h3_impl", "original")
    h3_implementations = ("original", "egfc-0.7", "egfc-0.8")
    if historical:
        h3_implementations += ("egfc-0.1", "egfc-0.2", "egfc-0.3", "egfc-0.4", "egfc-0.5", "egfc-0.6")
    else:
        h3_implementations += ("joint-evidence", *ARCHIVED_JOINT_EVIDENCE)
    if h3 not in h3_implementations or (h3 != "original" and spec.get("h3") != "on"):
        raise ValueError(f"Invalid H3 setting for {name}")
    if h3 == "egfc-0.8" and (spec["h1"] != "off" or spec["h2"] != "off"):
        raise ValueError(f"EGFC 0.8 requires the read-only backbone configuration for {name}")
    implementation, interface, consistency, repair = group_intent(spec)
    if h2 in ("frontier", "frontier-2.2") and (
        (spec["h1"] == "on" and implementation not in ARCHIVED_SCIC_IMPLEMENTATIONS)
        or spec.get("h3", "off") != "off"
    ):
        raise ValueError(f"Frontier H2 requires H3 off and uses SCIC if H1 is on for {name}")
    if h2 == "frontier-2.3" and (
        (spec["h1"] == "on" and implementation not in ARCHIVED_SCIC_IMPLEMENTATIONS)
        or (spec.get("h3") == "on" and h3 != "joint-evidence")
    ):
        raise ValueError(f"H2.3 uses SCIC if H1 is on and requires joint evidence if H3 is on for {name}")
    if h3 == "joint-evidence" and spec["h2"] == "on" and h2 != "frontier-2.3":
        raise ValueError(f"Joint evidence requires H2.3 if H2 is on for {name}")
    if h2 in ARCHIVED_DISPATCHES and (
        (spec["h1"] == "on" and implementation not in ARCHIVED_SCIC_IMPLEMENTATIONS)
        or (spec.get("h3") == "on" and h3 not in ARCHIVED_JOINT_EVIDENCE)
    ):
        raise ValueError(f"Source-based H2 requires SCIC if H1 is on and source-based H3 if H3 is on for {name}")
    if h2 == DISPATCH_H27 and spec.get("h3") == "on" and h3 != JOINT_EVIDENCE_35:
        raise ValueError(f"H2.7 requires H3.5 if H3 is on for {name}")
    if h3 in ARCHIVED_JOINT_EVIDENCE and spec["h2"] == "on" and h2 not in ARCHIVED_DISPATCHES:
        raise ValueError(f"Source-based H3 requires source-based H2 if H2 is on for {name}")
    if type(repair) is not int or repair not in (0, 1) or (spec["h1"] == "off" and implementation != "sira"):
        raise ValueError(f"Invalid intent setting for {name}")
    if implementation == "sira" and interface == "legacy":
        return
    if historical:
        if implementation == SCIC_V1 and interface in ("legacy", "compiled", "compiled-v3"):
            return
        if implementation == "plain-extractor" and interface in ("legacy", "compiled-v3") and repair == 0:
            return
    elif implementation in ARCHIVED_SCIC_IMPLEMENTATIONS and (interface, consistency, repair) == ("compiled-v3", "off", 0):
        return
    raise ValueError(f"Invalid intent setting for {name}")


def group_intent(spec):
    implementation = spec.get("intent_impl", SCIC_V1 if spec["h1"] == "on" else "sira")
    return (implementation, spec.get("intent_interface", "compiled-v3" if implementation in ARCHIVED_SCIC_IMPLEMENTATIONS else "legacy"),
            spec.get("intent_consistency", "off"), spec.get("intent_repair_limit", 0))


def method_identity(spec, semantic_max_calls):
    implementation, interface, consistency, repair = group_intent(spec)
    intent_options = {}
    if implementation in ARCHIVED_SCIC_IMPLEMENTATIONS:
        intent_options = {"repair_limit": repair, "interface": interface,
                          "consistency_checks": consistency == "on"}
    elif implementation == "plain-extractor":
        intent_options = {"interface": interface}
    identity = {"condition": "B" + "".join("1" if spec.get(key) == "on" else "0" for key in ("h1", "h2", "h3")),
            "intent_impl": implementation, "intent_options": intent_options,
            "h2_impl": spec["h2_impl"], "h2_options": {"semantic_max_calls": semantic_max_calls}
            if spec["h2_impl"] != "original" else {}}
    if spec.get("h3_impl", "original") != "original":
        identity["h3_impl"] = spec["h3_impl"]
    if spec.get("shared_network_format"):
        identity["shared_network_format"] = True
    if spec.get("minimal_network_format"):
        identity["minimal_network_format"] = True
    if spec.get("minimal_network_format_v2"):
        identity["minimal_network_format_v2"] = True
    return identity


def native_arguments(group, batch, protocol):
    spec = protocol["groups"][group]
    implementation, interface, consistency, repair = group_intent(spec)
    arguments = ["--input", str(batch / "input.jsonl"), "--output", str(batch / group),
            "--config", str(batch / "config.ini"), "--config-llm", protocol["private_llm_config_path"],
            "--h1", spec["h1"], "--h2", spec["h2"], "--h3", spec.get("h3", "off"),
            "--h2-impl", spec["h2_impl"], "--h2-max-semantic-calls", str(protocol["semantic_max_calls"]),
            "--intent-impl", implementation, "--intent-interface", interface,
            "--intent-consistency", consistency, "--intent-repair-limit", str(repair),
            "--member-transport", "shared-v3", "--split", "all", "--workers", "1",
            "--max-attempts", "1", "--simulated-user", "off", "--release-policy", "on_first_engagement",
            "--evaluation-protocol", EVALUATION_PROTOCOL, "--live-progress"]
    if spec.get("h3_impl", "original") != "original":
        arguments.extend(["--h3-impl", spec["h3_impl"]])
    if spec.get("minimal_network_format_v2"):
        arguments.append("--minimal-network-format-v2")
    if mode := protocol.get("llm_mode_override"):
        arguments.extend(["--llm-mode", mode])
    return arguments


def metric_definitions(repo, worktree):
    """Read the user-frozen definitions and code-bound domain criteria without a client."""
    specification = (repo / EVALUATION_RELATIVE).read_bytes()
    if sha256(specification) != EVALUATION_SHA256:
        raise ValueError("User-frozen evaluation specification changed; prepare a new protocol version")
    decoded = json.loads(specification)
    if decoded.get("protocol_id") != EVALUATION_PROTOCOL or [m["id"] for m in decoded.get("metrics", [])] != list(METRICS):
        raise ValueError("Unexpected nine-metric specification")
    path = worktree / SOURCE_ROOT / "scoring/fixed_metrics_v1.py"
    spec = importlib.util.spec_from_file_location("tapay_frozen_metric_definitions", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if module.METRIC_PROTOCOL != EVALUATION_PROTOCOL:
        raise ValueError("Scoring implementation uses a different evaluation protocol")
    return specification, module.NETWORK_TASK_SUCCESS_CONDITIONS


def prepare(args, worktree):
    repo = repository_root(worktree)
    if args.input is None:
        raise ValueError("Select an explicit NetPolicyShift input with --input")
    input_path = Path(args.input).resolve()
    config_path = (args.config or worktree / RUNTIME_CONFIG_RELATIVE).resolve()
    llm_path = (args.config_llm or DEFAULT_PROFILES).resolve()
    mode_override = getattr(args, "llm_mode", None)
    presets = current_groups(repo)
    selection = getattr(args, "group", None)
    if selection is not None and selection not in presets:
        raise ValueError(f"Unknown ERAINet group: {selection}")
    groups = ({selection: presets[selection]} if selection
              else {name: spec for name, spec in presets.items() if name != "B000"})
    groups = check_groups(groups)

    expected_sha, expected_count = None, None
    if input_path == (repo / DATASET_RELATIVE).resolve():
        manifest = json.loads(input_path.with_name("manifest.json").read_text(encoding="utf-8"))
        expected_sha, expected_count = manifest["sha256"], manifest["count"]
    data, ids = read_input(input_path, expected_sha=expected_sha, expected_count=expected_count)

    from network.cases import load_cases
    from scoring.fixed_metrics_v1 import validate_network_cases

    cases = load_cases(str(input_path))
    validate_network_cases(cases)
    if input_path.read_bytes() != data:
        raise ValueError("Input changed while validating NetPolicyShift data")
    conditions = {(case.runtime_policy.get("protocol"), case.runtime_policy.get("event_completion"),
                   case.runtime_policy.get("verification_max_calls")) for case in cases}
    if not all(case.has_staged_events for case in cases) or len(conditions) != 1:
        raise ValueError("Use a single staged NetPolicyShift protocol and verification limit")
    protocol_name, event_completion, limit = conditions.pop()
    staged_conditions = {"network_protocol": protocol_name, "event_completion": event_completion,
                         "verification_max_calls": limit}
    workflow_references = [case.workflow_reference for case in cases if case.workflow_reference is not None]
    input_sha = sha256(data)
    evaluation_bytes, task_conditions = metric_definitions(repo, worktree)
    display_bytes = (worktree / DISPLAY_RELATIVE).read_bytes()
    display = json.loads(display_bytes)
    sampling_bytes = json.dumps({"kind": "explicit_input", "input_sha256": input_sha,
                                 "case_ids": ids}, ensure_ascii=False, indent=2).encode()
    settings = public_config(merged_config(config_path, llm_path, mode_override))
    validate_public(settings)
    provider_mode = settings["LLM"].get("llm_mode")
    identity = source_identity(worktree)
    output_root = (args.output_root or repo / "outputs").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    experiment = "erainet_" + (selection or "comparison")
    prefix = f"{experiment}_{provider_mode}" if provider_mode else experiment
    batch = output_root / f"{prefix}_{datetime.now(SHANGHAI):%Y%m%d_%H%M%S}"
    batch.mkdir(exist_ok=False)
    (batch / "logs").mkdir()
    (batch / "input.jsonl").write_bytes(data)
    (batch / "evaluation_metrics_protocol.json").write_bytes(evaluation_bytes)
    (batch / "sampling_manifest.json").write_bytes(sampling_bytes)
    (batch / "display_protocol.json").write_bytes(display_bytes)
    write_json(batch / "task_success_conditions.json", task_conditions, exclusive=True)
    config = configparser.ConfigParser(interpolation=None)
    config.read_dict(settings)
    with (batch / "config.ini").open("x", encoding="utf-8") as stream:
        config.write(stream)
    write_json(batch / "source_identity.json", identity, exclusive=True)
    with tarfile.open(batch / "source_snapshot.tar", "w") as archive:
        for relative, expected in identity["files"].items():
            source = (worktree / relative).read_bytes()
            if sha256(source) != expected:
                raise ValueError("Source changed while preparing")
            entry = tarfile.TarInfo(relative)
            entry.size, entry.mode = len(source), 0o644
            archive.addfile(entry, io.BytesIO(source))
    protocol = {"protocol": ERAINET_PROTOCOL,
        "created_at": now(), "timezone": "Asia/Shanghai",
        "input_source": str(input_path), "input_sha256": input_sha, "case_ids": ids,
        "resume_layout": RESUME_LAYOUT,
        "groups": groups, "group_order": list(groups), "parallel_groups": len(groups), "workers_per_group": 1,
        "cases_per_group": len(ids), "planned_attempts": len(ids) * len(groups), "semantic_max_calls": args.h2_max_semantic_calls,
        "evaluation_protocol": EVALUATION_PROTOCOL, "metric_protocol": EVALUATION_PROTOCOL,
        "progress_protocol": PROGRESS_PROTOCOL, "display_protocol_file": "display_protocol.json",
        "display_protocol_sha256": sha256(display_bytes), "display_protocol": display,
        "evaluation_definition_file": "evaluation_metrics_protocol.json",
        "evaluation_definition_sha256": sha256(evaluation_bytes), "evaluation_definition_source": str(repo / EVALUATION_RELATIVE),
        "task_success_conditions_file": "task_success_conditions.json", "task_success_conditions": task_conditions,
        "task_success_conditions_sha256": sha256((batch / "task_success_conditions.json").read_bytes()),
        "sampling_manifest_file": "sampling_manifest.json", "sampling_manifest_sha256": sha256(sampling_bytes),
        "live_progress": True,
        "public_config": settings, "private_llm_config_path": str(llm_path), "private_llm_config_copied": False,
        "transport_policy": settings.get("TRANSPORT", {}), "transport_guard": TRANSPORT_GUARD,
        "preparation_reason": "Frozen input, nine-metric evaluation and visible terminal progress.",
        "source_commit": identity["commit"], "source_sha256": identity["source_sha256"],
        "source_identity_file": "source_identity.json", "source_snapshot": "source_snapshot.tar",
        "interpreter": sys.executable, "python_version": sys.version,
        "common": {"member_transport": "shared-v3", "split": "all", "workers": 1,
                   "max_attempts": 1, "release_policy": "on_first_engagement", "verification_max_calls": 2,
                   **staged_conditions},
        "historical_scores_reused": False, "same_api_all_groups": True,
        "execution": "Independent parallel group processes; sequential cases in each group; one parent endpoint lease.",
        "failure_policy": "One terminal record per assigned case; failures retained in NCR; classification uses V.",
        "limitations": ["Read-only network decisions, no deployment or traffic simulation",
                        "Different methods may incur different observed model call/token cost"]}
    if provider_mode:
        protocol["llm_mode_override"] = mode_override
        protocol["provider_metrics_file"] = "provider_metrics.json"
    if workflow_references:
        protocol["workflow_reference"] = {
            "input_field": "evaluation.workflow_reference",
            "annotated_cases": len(workflow_references),
            "rule_derived_development_cases": sum(
                reference.get("reference_status") == "rule_derived_development_reference"
                for reference in workflow_references
            ),
        }
    protocol["limitations"].append("NetPolicyShift uses automatically annotated research references.")
    protocol["commands"] = {group: [sys.executable, "-u", str(worktree / WORKER_RELATIVE),
                                      "--batch", str(batch), "--group", group] for group in groups}
    protocol["native_arguments"] = {group: native_arguments(group, batch, protocol) for group in groups}
    write_json(batch / "protocol.json", protocol, exclusive=True)
    write_json(batch / "batch_state.json", {"protocol": protocol["protocol"], "state": "prepared", "updated_at": now(),
        "groups": {group: {"state": "not_started", "completed_cases": 0} for group in groups}}, exclusive=True)
    write_json(batch / "frozen_files.json", {name: sha256((batch / name).read_bytes()) for name in sorted(FROZEN_FILES)})
    return batch


def read_frozen_batch(batch):
    frozen = json.loads((batch / "frozen_files.json").read_text())
    if set(frozen) != FROZEN_FILES:
        raise ValueError("Incomplete frozen-file manifest")
    for name, digest in frozen.items():
        if sha256((batch / name).read_bytes()) != digest:
            raise ValueError("Frozen preparation file changed: " + name)
    protocol = json.loads((batch / "protocol.json").read_text())
    if protocol.get("protocol") not in BATCH_PROTOCOLS:
        raise ValueError("Unsupported batch protocol")
    standard = protocol["protocol"] == PROTOCOL
    groups = check_groups(protocol["groups"], archive_protocol=protocol["protocol"])
    count = protocol["cases_per_group"]
    if standard and (groups != LEGACY_GROUPS or count != CASE_COUNT or protocol.get("input_sha256") != INPUT_SHA256):
        raise ValueError("Wrong five-group protocol or matrix")
    if (protocol.get("evaluation_protocol") != EVALUATION_PROTOCOL
            or protocol.get("metric_protocol") != EVALUATION_PROTOCOL
            or protocol.get("progress_protocol") != PROGRESS_PROTOCOL
            or protocol.get("group_order") != list(groups)
            or protocol.get("parallel_groups") != len(groups)
            or protocol.get("planned_attempts") != count * len(groups)
            or protocol.get("live_progress") is not True):
        raise ValueError("Wrong batch evaluation or progress protocol")
    if (sha256((batch / "evaluation_metrics_protocol.json").read_bytes()) != EVALUATION_SHA256
            or protocol.get("evaluation_definition_sha256") != EVALUATION_SHA256):
        raise ValueError("Frozen nine-metric specification changed")
    task_bytes = (batch / "task_success_conditions.json").read_bytes()
    if (sha256(task_bytes) != protocol.get("task_success_conditions_sha256")
            or json.loads(task_bytes) != protocol.get("task_success_conditions")):
        raise ValueError("Frozen task-success conditions changed")
    if (frozen["sampling_manifest.json"] != protocol.get("sampling_manifest_sha256")
            or standard and frozen["sampling_manifest.json"] != SAMPLING_MANIFEST_SHA256):
        raise ValueError("Frozen sampling manifest changed")
    display_bytes = (batch / "display_protocol.json").read_bytes()
    if (sha256(display_bytes) != protocol.get("display_protocol_sha256")
            or json.loads(display_bytes) != protocol.get("display_protocol")):
        raise ValueError("Frozen terminal-display specification changed")
    if protocol.get("transport_guard") != TRANSPORT_GUARD:
        raise ValueError("Transport guard differs from the frozen rerun policy")
    _, ids = read_input(batch / "input.jsonl", expected_sha=protocol["input_sha256"], expected_count=count)
    if ids != protocol["case_ids"]:
        raise ValueError("Frozen input order changed")
    return protocol


def batch_config(batch, protocol):
    return merged_config(batch / "config.ini", Path(protocol["private_llm_config_path"]),
                         protocol.get("llm_mode_override"))


def validate_prepared(batch):
    protocol = read_frozen_batch(batch)
    if protocol["protocol"] != ERAINET_PROTOCOL:
        raise ValueError("Historical batches belong to the source TAPay project")
    source = json.loads((batch / "source_identity.json").read_text())
    source_root, _ = runtime_source_hashes(source["files"])
    require_current_layout(source_root)
    settings = public_config(batch_config(batch, protocol))
    validate_public(settings)
    if settings != protocol["public_config"]:
        raise ValueError("Current public provider/runtime settings differ from frozen batch")
    if settings.get("TRANSPORT", {}) != protocol.get("transport_policy"):
        raise ValueError("Transport settings differ from frozen rerun policy")
    current = source_identity(Path(source["worktree"]))
    if current["commit"] != source["commit"] or current["source_sha256"] != source["source_sha256"]:
        raise ValueError("Research source changed after preparation")
    if Path(sys.executable).resolve() != Path(protocol["interpreter"]).resolve():
        raise ValueError("Use the interpreter frozen in protocol.json")
    return protocol


def require_parent(batch, group):
    state = json.loads((batch / "batch_state.json").read_text())
    lock = json.loads((batch / "execution.lock").read_text())
    parent_pid = os.getppid()
    nonce = os.environ.get("TAPAY_H2_BATCH_NONCE")
    if (state.get("state") != "running" or state.get("launcher_pid") != parent_pid
            or lock.get("pid") != parent_pid or not nonce
            or lock.get("nonce") != nonce or state.get("nonce") != nonce
            or state.get("groups", {}).get(group, {}).get("state") not in ("launching", "running")):
        raise ValueError("Worker has no live authorized parent lease")
    recorded = state["groups"][group].get("pid")
    if recorded is not None and recorded != os.getpid():
        raise ValueError("Worker PID does not match batch state")
    return state


def run_assigned(arguments, parallel_groups, public_settings):
    from experiments import case_worker
    sys.argv = ["case_worker", *arguments]
    args = case_worker.get_args()
    args.batch_parallel_groups = parallel_groups
    # The identity and client share one verified snapshot of the private configuration.
    config = (case_worker.load_config(args.config, args.config_llm, args.llm_mode) if args.llm_mode
              else case_worker.load_config(args.config, args.config_llm))
    settings = public_config(config)
    validate_public(settings)
    if settings != public_settings:
        raise ValueError("Current public provider/runtime settings differ from frozen batch")
    return case_worker._main(args, config=config)


def assigned_case_ids(protocol, group):
    if "assignments" in protocol:
        return protocol["assignments"][group]
    return protocol["case_ids"]


def native_complete(batch, group, protocol):
    directory = batch / group
    try:
        rows = [json.loads(line) for line in (directory / "metrics_per_case.jsonl").read_text().splitlines() if line.strip()]
        summary = json.loads((directory / "metrics_summary.json").read_text())
        identity = json.loads((directory / "run_identity.json").read_text())
        source = json.loads((batch / "source_identity.json").read_text())
        source_root, expected_code = runtime_source_hashes(source["files"])
        require_current_layout(source_root)
        ids = assigned_case_ids(protocol, group)
        method = method_identity(protocol["groups"][group], protocol["semantic_max_calls"])
        identity_ok = (identity.get("case_ids") == ids
            and identity.get("input_sha256") == protocol["input_sha256"] and identity.get("workers") == 1
            and identity.get("split") == "all" and identity.get("max_attempts") == 1
            and identity.get("batch_parallel_groups") == protocol["parallel_groups"]
            and identity.get("member_transport") == "shared-v3"
            and identity.get("evaluation_protocol") == EVALUATION_PROTOCOL
            and identity.get("task_success_conditions") == protocol["task_success_conditions"]
            and identity.get("code_sha256") == expected_code
            and all(identity.get(key, {}) == expected for key, expected in method.items()))
        for section, values in protocol["public_config"].items():
            identity_ok = identity_ok and identity.get("config", {}).get(section) == values
        if (not identity_ok or [row.get("case_id") for row in rows] != ids
                or summary.get("n_cases") != len(ids) or summary.get("metric_protocol") != EVALUATION_PROTOCOL
                or summary.get("total_assigned_cases") != len(ids)
                or summary.get("coverage", {}).get("n_A") != len(ids)
                or summary.get("coverage", {}).get("n_completed") != len(ids)
                or any(type(row.get("normal_completion")) is not bool for row in rows)
                or any(name not in summary for name in METRICS)
                or any(value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                                             or not 0 <= value <= 1)
                       for value in (summary.get(name) for name in METRICS))):
            return False
        for case_id in ids:
            case = directory / "cases" / case_id
            attempts = list((case / "attempts").glob("*/prediction.json"))
            if len(attempts) != 1 or not (case / "prediction.json").is_file():
                return False
            if (case / "prediction.json").read_bytes() != attempts[0].read_bytes():
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def progress(batch, group):
    directory = batch / group / "cases"
    return sum(1 for p in directory.glob("*/attempts/*/prediction.json") if p.is_file())


class TransportFailure(RuntimeError):
    """A batch-level infrastructure fault; never a task-level semantic result."""


class TransportMonitor:
    """Tail native HTTP audit events without inspecting or logging request bodies.

    Consecutive errors span case boundaries and reset only after a successful HTTP
    response. Parse failures and semantic verdicts do not enter these counters.
    """
    ERROR_TYPES = {"ConnectError", "ConnectTimeout", "ReadError", "ReadTimeout",
        "WriteError", "WriteTimeout", "PoolTimeout", "ProxyError", "RemoteProtocolError",
        "NetworkError", "TimeoutException", "SSLCertVerificationError"}

    def __init__(self, batch, protocol, started_at=None, *, checkpoint=None):
        self.batch, self.protocol = Path(batch), protocol
        self.policy = protocol["transport_guard"]
        self.started = self._timestamp(started_at) if started_at else time.time()
        self.checkpoint = checkpoint
        groups = protocol.get("groups", LEGACY_GROUPS)
        self.groups = {group: {"case_index": 0, "consecutive_errors": 0,
            "total_errors": 0, "last_success_at": None, "last_error_at": None,
            "last_error_type": None, "last_http_status": None, "last_case_id": None}
            for group in groups}
        self.files = {}
        self.unrecovered_calls = {group: set() for group in groups}

    @staticmethod
    def _timestamp(value):
        try:
            return datetime.fromisoformat(value).timestamp()
        except (TypeError, ValueError):
            return time.time()

    def _observe(self, group, event, case_id):
        if event.get("event") != "http_end":
            return
        record = self.groups[group]
        status = event.get("http_status")
        recorded_at = event.get("recorded_at") or event.get("finished_at")
        call_id = event.get("call_id") or "unknown_http_call"
        if type(status) is int and 200 <= status < 300 and event.get("status") != "error":
            self.unrecovered_calls[group].discard(call_id)
            record.update(consecutive_errors=0, last_success_at=recorded_at,
                          last_http_status=status, last_case_id=case_id)
            return
        error = event.get("error")
        error_type = error.get("error_type") if isinstance(error, dict) else None
        auth = status in self.policy["auth_statuses"]
        transport = error_type in self.ERROR_TYPES or (type(status) is int and (status == 429 or status >= 500))
        if not auth and not transport:
            return
        self.unrecovered_calls[group].add(call_id)
        record.update(consecutive_errors=record["consecutive_errors"] + 1,
            total_errors=record["total_errors"] + 1, last_error_at=recorded_at,
            last_error_type=error_type or "HTTPStatusError", last_http_status=status,
            last_case_id=case_id)
        if auth:
            raise TransportFailure(f"{group}: provider authentication/authorization status {status}; all groups stopped")
        if record["consecutive_errors"] >= self.policy["consecutive_error_limit"]:
            raise TransportFailure(f"{group}: {record['consecutive_errors']} consecutive transport failures; all groups stopped")

    def poll_group(self, group):
        record = self.groups[group]
        case_ids = (self.checkpoint["assignments"][group] if self.checkpoint is not None
                    else assigned_case_ids(self.protocol, group))
        while record["case_index"] < len(case_ids):
            case_id = case_ids[record["case_index"]]
            number = self.checkpoint["attempt_numbers"][group][case_id] if self.checkpoint is not None else 1
            attempt = self.batch / group / "cases" / case_id / "attempts" / f"{number:04d}"
            path = attempt / "call_audit/events.jsonl"
            position, partial = self.files.get(path, (0, b""))
            try:
                with path.open("rb") as stream:
                    stream.seek(position)
                    chunk = stream.read()
                    position = stream.tell()
            except FileNotFoundError:
                chunk = b""
            lines = (partial + chunk).split(b"\n")
            self.files[path] = (position, lines[-1])
            for line in lines[:-1]:
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                self._observe(group, event, case_id)
            prediction_path = attempt / "prediction.json"
            if not prediction_path.exists():
                break
            # A terminal prediction can appear just after the first tail read;
            # consume the final audit append before deciding whether SDK recovery occurred.
            if path.exists() and path.stat().st_size > position:
                continue
            try:
                prediction = json.loads(prediction_path.read_text())
            except (OSError, ValueError):
                break  # The native atomic publication may still be in progress.
            if (prediction.get("failure") in self.policy["terminal_failure_categories"]
                    and self.unrecovered_calls[group]):
                raise TransportFailure(f"{group}: case {case_id} ended with {prediction['failure']} "
                    "and an unrecovered audited transport failure; all groups stopped")
            self.unrecovered_calls[group].clear()
            record["case_index"] += 1
        reference = (self._timestamp(record["last_success_at"])
                     if record["last_success_at"] else self.started)
        if (record["consecutive_errors"] and
                time.time() - reference >= self.policy["no_success_seconds"]):
            raise TransportFailure(f"{group}: no successful HTTP response for at least "
                f"{self.policy['no_success_seconds']} seconds while transport failures continue; all groups stopped")

    def snapshot(self):
        return {group: dict(record) for group, record in self.groups.items()}


def summarize(batch, protocol):
    specs = protocol["groups"]
    if not all(native_complete(batch, group, protocol) for group in specs):
        raise ValueError("Incomplete native results; final comparison withheld")
    groups, by_id = [], {}
    for group, spec in specs.items():
        directory = batch / group
        summary = json.loads((directory / "metrics_summary.json").read_text())
        rows = [json.loads(line) for line in (directory / "metrics_per_case.jsonl").read_text().splitlines() if line.strip()]
        by_id[group] = {row["case_id"]: row for row in rows}
        groups.append({"id": group, **spec, "source": str(directory), "source_mode": "new_run",
                       "identity_sha256": sha256((directory / "run_identity.json").read_bytes()), "native_metrics": summary})
    write_comparison(batch, protocol, groups, by_id)


def write_comparison(batch, protocol, groups, by_id, *, continuation=None, recover=False):
    """Render the common report from an already verified full cohort."""
    specs = protocol["groups"]
    standard = protocol["protocol"] == PROTOCOL
    order = protocol["group_order"]
    pairs = PAIRS if standard else tuple((group, order[0]) for group in order[1:])
    comparisons = []
    metrics = {g["id"]: g["native_metrics"] for g in groups}
    delta = lambda left, right: left - right if left is not None and right is not None else None
    for left, right in pairs:
        lm, rm = metrics[left], metrics[right]
        paired = [i for i in protocol["case_ids"] if by_id[left][i].get("normal_completion") is True
                  and by_id[right][i].get("normal_completion") is True]
        wins = sum(bool(by_id[left][i].get("correct")) and not bool(by_id[right][i].get("correct")) for i in paired)
        losses = sum(not bool(by_id[left][i].get("correct")) and bool(by_id[right][i].get("correct")) for i in paired)
        comparisons.append({"left": left, "right": right,
            "metric_deltas": {name: delta(lm[name], rm[name]) for name in METRICS},
            "paired_normal_completion_n": len(paired),
            "accuracy_only_wins": wins, "accuracy_only_losses": losses})
    generated_at = now()
    cases_per_group = protocol["cases_per_group"]
    comparison = {"protocol": protocol["protocol"], "state": "complete", "generated_at": generated_at,
        "metric_protocol": EVALUATION_PROTOCOL, "metric_order": list(METRICS),
        "report_file": "results.md", "report_sections": ["实验内容", "结论", "评价指标", "附录"],
        "planned_cases_per_group": cases_per_group, "historical_scores_reused": False,
        "task_metrics_recomputed": continuation is not None,
        "groups": groups, "paired_comparisons": comparisons}
    public_llm = protocol["public_config"]["LLM"]
    model = public_llm["deployment_name"]
    title = "五组 H2 对照结果" if standard else "ERAINet 网络意图实验结果"
    description = ("比较ICAV在纯骨干和SCIC骨干上的效果，以及DOVA、ICAV分别替换H2后的差异。"
                   if standard else "使用冻结的组别配置评测只读网络意图决策。")
    if continuation is None:
        data_description = f"各组使用同一份冻结的网络意图数据，每组{cases_per_group}条。"
        execution_description = f"本批并行运行{len(groups)}组，每组单 worker，每条一次首尝试。"
    else:
        comparison.update(protocol=continuation["protocol"], continuation=continuation,
                          terminations_combined_across_segments=True)
        data_description = (f"使用原批次固定的网络意图数据，每组{cases_per_group}条。"
                            "表中每个样本均对应一条已落盘的终止记录。")
        execution_description = (f"本段接续前已有{continuation['preserved_cases']}条终止记录，"
                                 f"本段新增{continuation['new_cases']}条。各组每段使用一个 worker。")
    group_labels = [f"`{row['id']}` 为{row['label']}" for row in groups]
    lines = [f"# {title}", "", "## 实验内容", "", description, "",
        data_description,
        f"模型为 `{model}`。{execution_description}", "",
        "各组分别为" + "、".join(group_labels) + "。", ""]
    if standard:
        lines += ["SCIC采用作用域解析＋受约束编译，关闭额外解析检查修复。五组均关闭H3。", ""]
    else:
        lines += ["| 组 | H1/意图 | H2/实现 | H3 |", "|---|---|---|---|"]
        for group, spec in specs.items():
            implementation, interface, _, _ = group_intent(spec)
            intent = f"{implementation}/{interface}" if spec["h1"] == "on" else "关闭"
            h2 = spec["h2_impl"] if spec["h2"] == "on" else "关闭"
            h3 = spec.get("h3_impl", spec.get("h3", "off")) if spec.get("h3") == "on" else "off"
            lines.append(f"| {group} | {intent} | {h2} | {h3} |")
        lines.append("")
    lines += ["## 结论", ""]
    conclusion_metrics = (("accuracy", "Accuracy"), ("tsr", "TSR"), ("ncr", "NCR"), ("fer", "FER"))
    for pair in comparisons:
        changes = []
        for name, label in conclusion_metrics:
            value = pair["metric_deltas"][name]
            changes.append(f"{label}无法比较（N/A）" if value is None
                           else f"{label}差{value * 100:+.2f}个百分点")
        lines.append(f"- {specs[pair['left']]['label']}相对{specs[pair['right']]['label']}的"
                     + "，".join(changes) + "。")
    if not comparisons:
        coverage = groups[0]["native_metrics"]["coverage"]
        lines.append(f"本组完成了全部{cases_per_group}条，正常完成{coverage['n_V']}条。")
    else:
        lines.extend(["", "结合NCR和各项有效分母解读本批观测差异。"])
    lines += ["",
        "## 评价指标", "",
        "FER越低越好，其余指标越高越好；无适用参考或有效分母为0时为N/A。", "",
        "| 组 | 配置 | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | TSR ↑ | FER ↓ | NCR ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    pct = lambda value: "N/A" if value is None else f"{value * 100:.2f}%"
    difference = lambda value: "N/A" if value is None else f"{value * 100:+.2f}"
    for row in groups:
        m = row["native_metrics"]
        lines.append(f"| {row['id']} | {row['label']} | " + " | ".join(pct(m[name]) for name in REPORT_METRICS) + " |")
    lines += ["", "## 附录", "", "### 统计口径与有效分母", "",
              "采用 evaluation-nine-metrics-v1。Accuracy、Precision、Recall、F1仅统计正常完成集合V；后三项为三类宏平均。",
              f"NCR为n(V)/{cases_per_group}，TSR统计V∩T。", "",
              "| 组 | A | 已结束 | V | V∩T | FER非执行参考分母 | 失败 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in groups:
        coverage = row["native_metrics"]["coverage"]
        columns = ("n_A", "n_completed", "n_V", "n_V_intersect_T", "fer_reference_nonexecution", "n_failed")
        lines.append(f"| {row['id']} | " + " | ".join(str(coverage[name]) for name in columns) + " |")
    if comparisons:
        lines += ["", "### 组间差值", "",
            "下表为左组减右组，单位为百分点。各指标沿用各组规定的有效分母。", "",
            "| 左组－右组 | Accuracy | Precision | Recall | F1 | TSR | FER | NCR | 双方正常完成数 | Accuracy独赢／独输 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for pair in comparisons:
            lines.append(f"| {pair['left']} − {pair['right']} | "
                         + " | ".join(difference(pair["metric_deltas"][name]) for name in REPORT_METRICS)
                         + f" | {pair['paired_normal_completion_n']} | {pair['accuracy_only_wins']}/{pair['accuracy_only_losses']} |")
        lines += ["", "Accuracy独赢／独输仅统计双方均正常完成的样本交集。"]
    lines += ["",
        "### 来源、协议与适用范围", "",
        f"生成：{generated_at}（Asia/Shanghai）。状态：complete。",
        f"输入来源：`{protocol['input_source']}`；输入SHA256：`{protocol['input_sha256']}`。",
        f"模型：`{model}`；服务：`{public_llm.get('base_url', '')}`。以上均来自本批冻结配置，不重新读取当前llm.ini。",
        f"源码提交：`{protocol['source_commit']}`；源码SHA256：`{protocol['source_sha256']}`。", "",
        "机器可读组间结果见[comparison.json](comparison.json)。", ""]
    if continuation is None:
        lines += ["完整公开设置、预算和任务成功条件见[冻结协议](protocol.json)。", "",
                  "| 组 | 原生逐例评分 | 原生汇总 | 运行身份SHA256 |", "|---|---|---|---|"]
        for row in groups:
            group = row["id"]
            lines.append(f"| {group} | [逐例评分]({group}/metrics_per_case.jsonl) | "
                         f"[汇总]({group}/metrics_summary.json) | "
                         f"[`{row['identity_sha256']}`]({group}/run_identity.json) |")
        lines += ["", "读取本批原生新口径评分，不重新评分。"]
    else:
        lines += [
            f"原始设置见[原批次冻结协议]({continuation['original_protocol_link']})。"
            f"运行详情见[续跑记录]({continuation.get('details_link', 'protocol.json')})，"
            "每条预测的路径与身份见[来源清单](terminal_sources.json)。", "",
            f"每组{cases_per_group}条终止记录按冻结评分器统一汇总。逐条结果关联原生运行身份和调用审计。"
            "中断时尚未写出终止记录的样本在下一段从该样本起点执行。", "",
        ]
    lines.extend(["", "评测成功条件适用于只读网络决策契约。不同模块的实际调用成本见原生审计。", ""])
    if standard:
        lines.extend(["数据取自既有200条合成开发数据的固定随机100条子集，未经独立人工复核。", "",
                      "组间对照估计新H2相对关闭H2的增益。", ""])
    if not recover:
        for name in ("comparison.json", "results.md"):
            if (batch / name).exists():
                raise FileExistsError(batch / name)
    write_json(batch / "comparison.json", comparison)
    temporary = batch / ".results.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(batch / "results.md")


def create_terminal_view(batch, protocol, worktree):
    """Display failures must not change model execution or experiment accounting."""
    try:
        spec = importlib.util.spec_from_file_location("tapay_terminal_view", worktree / "scripts/terminal_progress.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module.TerminalProgress(batch, protocol)
    except Exception as error:
        print(f"Progress display unavailable ({type(error).__name__}); native logs remain available.", flush=True)
        return None


def update_terminal_view(view, state, *, force=False, finished=False):
    if view is None:
        return None
    try:
        if finished:
            view.finish(state)
            return None
        view.poll(state, force=force)
        return view
    except Exception as error:
        print(f"Progress display disabled ({type(error).__name__}); experiment continues with native logs.", flush=True)
        return None


def terminal_message(view, message):
    try:
        if view is not None:
            view.clear()
    except Exception:
        pass
    print(message, flush=True)


def execute(batch):
    with interrupt_on_termination():
        return _execute(batch)


@contextmanager
def interrupt_on_termination():
    """Turn termination into the same managed-child cleanup as Ctrl-C."""
    previous = signal.getsignal(signal.SIGTERM)
    stopping = [False]
    def terminated(signum, frame):
        if not stopping[0]:
            stopping[0] = True
            raise KeyboardInterrupt("Launcher received SIGTERM")
    signal.signal(signal.SIGTERM, terminated)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _execute(batch):
    protocol = validate_prepared(batch)
    state_path = batch / "batch_state.json"
    state = json.loads(state_path.read_text())
    if state.get("state") != "prepared" or any((batch / g).exists() for g in protocol["groups"]):
        raise ValueError("Batch already started or native output exists")
    worktree = Path(json.loads((batch / "source_identity.json").read_text())["worktree"])
    sys.path.insert(0, str(worktree / SOURCE_ROOT))
    from language_models.endpoint_lease import provider_lease
    config = batch_config(batch, protocol)
    if protocol.get("provider_metrics_file"):
        from language_models.chat_client import require_provider_key
        require_provider_key(config["LLM"])
    view = create_terminal_view(batch, protocol, worktree)

    def finalize(state):
        if any(group["state"] != "complete" for group in state["groups"].values()):
            return False
        summarize(batch, protocol)
        return True

    with provider_lease(config):
        return run_groups(batch, protocol, worktree, view, finalize)


def run_groups(batch, protocol, worktree, view, finalize, *, checkpoint=None):
    """Launch the assigned group processes under the caller's provider lease."""
    state_path = batch / "batch_state.json"
    state = json.loads(state_path.read_text())
    processes, logs = {}, {}
    nonce = secrets.token_hex(24)
    started_at = now()
    lock = batch / "execution.lock"
    groups = protocol["group_order"]
    if checkpoint is not None:
        archive = batch / checkpoint["details_link"]
        write_json(archive, {"previous_state": state,
                             "previous_lock": json.loads(lock.read_text()) if lock.is_file() else None,
                             "started_at": started_at, "active_groups": list(checkpoint["assignments"]),
                             "assignments": checkpoint["assignments"],
                             "preserved_counts": checkpoint["preserved_counts"]}, exclusive=True)
        groups = list(checkpoint["assignments"])
        state["groups"] = {group: {
            **(state["groups"].get(group, {}) if group not in groups else {}),
            "state": "complete" if group not in groups else "not_started",
            "completed_cases": count,
        } for group, count in checkpoint["preserved_counts"].items()}
        state.update(resumed_at=started_at, last_resume=checkpoint["details_link"])
        for key in ("finished_at", "transport_failure", "transport_guard", "error_type"):
            state.pop(key, None)
    write_json(lock, {"pid": os.getpid(), "nonce": nonce, "started_at": started_at}, exclusive=checkpoint is None)
    state.update(state="running", launcher_pid=os.getpid(), nonce=nonce,
                 started_at=state.get("started_at") or started_at, updated_at=started_at)
    write_json(state_path, state)
    view = update_terminal_view(view, state, force=True)
    monitor = TransportMonitor(batch, protocol, started_at, checkpoint=checkpoint)
    try:
        # Launch every assigned group before waiting for any one of them.
        for group in groups:
            log = (batch / "logs" / f"{group}.log").open("a" if checkpoint is not None else "x", encoding="utf-8")
            logs[group] = log
            entry = state["groups"][group]
            entry.update(state="launching", started_at=now())
            if checkpoint is not None:
                log.write(f"\nRESUME {entry['started_at']} {entry['completed_cases']}/{protocol['cases_per_group']}\n")
                log.flush()
            write_json(state_path, state)
            try:
                process = subprocess.Popen(protocol["commands"][group], cwd=worktree, stdout=log,
                    stderr=subprocess.STDOUT, env={**os.environ, "TAPAY_H2_BATCH_NONCE": nonce})
            except OSError as error:
                entry.update(state="launch_failed", error_type=type(error).__name__, finished_at=now())
                log.write("Launcher failed to create group process: " + type(error).__name__ + "\n")
                log.flush()
                write_json(state_path, state)
                view = update_terminal_view(view, state, force=True)
                continue
            processes[group] = process
            entry.update(state="running", pid=process.pid)
            state["updated_at"] = now()
            write_json(state_path, state)
            terminal_message(view, f"START {group} PID={process.pid} {now()}")
            view = update_terminal_view(view, state, force=True)
        pending = set(processes)
        while pending:
            for group in list(pending):
                process = processes[group]
                state["groups"][group]["completed_cases"] = progress(batch, group)
                monitor.poll_group(group)
                code = process.poll()
                if code is not None:
                    complete = code == 0 and native_complete(batch, group, protocol)
                    state["groups"][group].update(returncode=code, finished_at=now(),
                        state="complete" if complete else "incomplete")
                    logs[group].close()
                    pending.remove(group)
                    terminal_message(view, f"END {group} state={state['groups'][group]['state']} code={code}")
            state["updated_at"] = now()
            state["transport_guard"] = monitor.snapshot()
            write_json(state_path, state)
            view = update_terminal_view(view, state)
            if pending:
                time.sleep(2)
        if finalize(state):
            state.update(state="complete", finished_at=now(), updated_at=now())
            write_json(state_path, state)
            publish_provider_metrics(batch, protocol, state)
            view = update_terminal_view(view, state, finished=True)
            return 0
        state.update(state="incomplete", finished_at=now(), updated_at=now())
        write_json(state_path, state)
        publish_provider_metrics(batch, protocol, state)
        view = update_terminal_view(view, state, finished=True)
        return 1
    except BaseException as error:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            if process.poll() is None:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for group, process in processes.items():
            state["groups"][group]["completed_cases"] = progress(batch, group)
            if state["groups"][group]["state"] in ("running", "launching"):
                state["groups"][group].update(state="transport_interrupted" if isinstance(error, TransportFailure)
                    else "interrupted", returncode=process.poll(), finished_at=now())
        state.update(state="transport_failed" if isinstance(error, TransportFailure) else
                     "interrupted" if isinstance(error, KeyboardInterrupt) else "incomplete",
                     error_type=type(error).__name__, finished_at=now(), updated_at=now())
        if isinstance(error, TransportFailure):
            state.update(transport_guard=monitor.snapshot(), finished_at=now())
            state["transport_failure"] = {"reason": str(error), "recorded_at": now(),
                "policy": protocol["transport_guard"],
                "groups": monitor.snapshot(), "automatic_retry": False,
                "first_attempt_records_preserved": True}
        write_json(state_path, state)
        publish_provider_metrics(batch, protocol, state)
        view = update_terminal_view(view, state, finished=True)
        if isinstance(error, TransportFailure):
            print(f"TRANSPORT_FAILURE {error}", flush=True)
            return 3
        raise
    finally:
        for log in logs.values():
            if not log.closed:
                log.close()


def publish_provider_metrics(batch, protocol, state):
    if filename := protocol.get("provider_metrics_file"):
        from language_models.usage_metrics import batch_provider_metrics

        try:
            metrics = batch_provider_metrics(batch, protocol, state, finished_at=state["finished_at"])
            write_json(batch / filename, metrics)
        except (OSError, ValueError, KeyError) as error:
            print(f"Could not aggregate provider metrics ({type(error).__name__}); request audit remains available.",
                  file=sys.stderr, flush=True)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--group", choices=current_groups(Path(__file__).resolve().parents[1]))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--config-llm", type=Path)
    parser.add_argument("--llm-mode", choices=MODES)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--h2-max-semantic-calls", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.batch and any((args.input, args.group, args.config, args.config_llm, args.llm_mode, args.output_root)):
        parser.error("Prepared batches use their frozen protocol; no preparation overrides")
    return args


def main():
    args = get_args()
    worktree = Path(__file__).resolve().parents[1]
    try:
        batch = args.batch.resolve() if args.batch else prepare(args, worktree)
        protocol = validate_prepared(batch)
        print(f"Batch: {batch} | {protocol['parallel_groups']} parallel groups | "
              f"{protocol['cases_per_group']} cases per group | {EVALUATION_PROTOCOL}", flush=True)
        if args.execute:
            return execute(batch)
        print("Prepared only; no provider calls or scheduled tasks.")
        print(shlex.join([sys.executable, str(Path(__file__).with_name("run_experiment_terminal.py").resolve()),
                          "--execute", "--batch", str(batch)]))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
