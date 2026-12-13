"""Read one terminal prediction per case across a frozen experiment and its continuations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import ModuleType

import batch_runner as native


RESUME_PROTOCOL = "tapay-continuation-v1"
LEGACY_SUFFIX = "h2-five-100-suffix-continuation-v1"
SEGMENT_PROTOCOLS = {RESUME_PROTOCOL, LEGACY_SUFFIX}
SEGMENT_FILES = {"protocol.json", "input.jsonl", "config.ini", "source_identity.json"}
RESUME_HISTORY = "resume_history"
ARCHIVED_CASES = "model/payment/cases.py"
ARCHIVED_SCORER = "model/scoring/fixed_metrics_v1.py"
NETWORK_SCORE_SOURCES = ("network/cases.py", "network/roles.py", "scoring/fixed_metrics_v1.py",
                         "scoring/network_metrics.py")
ARCHIVE_MODULES = {
    ARCHIVED_CASES: "d95bc3b1a1b435ad5c25abfafd73191fc9788661a62779d479a28df9c9ed9d25",
    ARCHIVED_SCORER: "8162344a53ad4f9e4060521a272202ce46c1a7905722ebfb2ab346a8b46a0d96",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return native.sha256(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def snapshot_module(batch, source, relative):
    expected = ARCHIVE_MODULES[relative]
    require(source["files"].get(relative) == expected,
            f"不支持该归档的样本或评分源码指纹：{relative}")
    snapshot = batch / "source_snapshot.tar"
    try:
        with tarfile.open(snapshot, mode="r:") as archive:
            members = [member for member in archive if member.name == relative]
            require(len(members) == 1 and members[0].isfile(),
                    f"源码归档缺少唯一的常规文件：{relative}")
            with archive.extractfile(members[0]) as stream:
                data = stream.read()
    except (OSError, tarfile.TarError) as error:
        raise ValueError(f"无法读取冻结批次的源码：{relative}") from error
    require(native.sha256(data) == expected, f"归档源码哈希不一致：{relative}")
    name = f"_erainet_archived_{Path(relative).stem}_{expected}"
    if name not in sys.modules:
        module = ModuleType(name)
        module.__file__ = f"{snapshot}:{relative}"
        # Register the dataclass's producing module before evaluating its annotations.
        code = compile(data, module.__file__, "exec")
        sys.modules[name] = module
        try:
            exec(code, module.__dict__)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


@dataclass
class Segment:
    directory: Path
    plan: dict
    assignments: dict
    parallel_groups: int

    def state(self):
        return read_json(self.directory / "batch_state.json")


@dataclass
class TerminalRecord:
    metric: dict
    prediction: Path
    batch: Path
    sha256: str
    identity_sha256: str

    def provenance(self):
        return {"batch": str(self.batch), "prediction": str(self.prediction), "sha256": self.sha256,
                "run_identity_sha256": self.identity_sha256}


def origin_path(selected):
    selected = Path(selected).resolve()
    plan = read_json(selected / "protocol.json")
    if plan.get("protocol") in SEGMENT_PROTOCOLS:
        original = Path(plan["original_batch"]).resolve()
        require(selected.parent in (original.parent, original / RESUME_HISTORY),
                "续跑记录与原批次路径不一致。")
        return original
    return selected


def read_segment(directory, original, protocol, plan):
    hashes = read_json(directory / "frozen_files.json")
    source_files = SEGMENT_FILES if plan["protocol"] == RESUME_PROTOCOL else {
        "protocol.json", "input.jsonl", "config.ini", "continue_experiment.py"}
    require(set(hashes) == source_files
            and all(sha(directory / name) == hashes[name] for name in hashes)
            and plan["original_protocol_sha256"] == sha(original / "protocol.json")
            and hashes["input.jsonl"] == protocol["input_sha256"]
            and hashes["config.ini"] == sha(original / "config.ini"),
            f"续跑段身份校验失败：{directory.name}")
    if plan["protocol"] == RESUME_PROTOCOL:
        require(hashes["source_identity.json"] == sha(original / "source_identity.json"),
                f"续跑段源码身份不同：{directory.name}")
        assignments = plan["assignments"]
    else:
        assignments = {plan["continuation_group"]: plan["pending_case_ids"]}
    require(list(assignments) == [group for group in protocol["groups"] if group in assignments],
            f"续跑段包含未知或乱序组别：{directory.name}")
    for group, ids in assignments.items():
        selected_ids = set(ids)
        require(ids and ids == [case_id for case_id in protocol["case_ids"] if case_id in selected_ids],
                f"续跑段样本顺序不符：{directory.name}/{group}")
    return Segment(directory, plan, assignments, len(assignments))


class Cohort:
    def __init__(self, selected):
        worktree = Path(__file__).resolve().parents[1]
        from experiments.run_integrity import digest

        self.original = origin_path(selected)
        self.protocol = native.read_frozen_batch(self.original)
        self.protocol_hash = sha(self.original / "protocol.json")
        self.source = read_json(self.original / "source_identity.json")
        self.source_root, self.model_hashes = native.runtime_source_hashes(self.source["files"])
        if ARCHIVED_CASES in self.model_hashes:
            case_reader = snapshot_module(self.original, self.source, ARCHIVED_CASES)
            scorer = snapshot_module(self.original, self.source, ARCHIVED_SCORER)
            summarize, network_case_metrics = scorer.summarize, scorer.network_case_metrics
        else:
            for relative in NETWORK_SCORE_SOURCES:
                archived_name = f"{self.source_root}/{relative}"
                path = worktree / native.SOURCE_ROOT / relative
                require(path.is_file() and sha(path) == self.model_hashes.get(archived_name),
                        f"当前样本或评分源码与冻结批次不一致：{archived_name}")
            from network import cases as case_reader
            from scoring.fixed_metrics_v1 import summarize
            from scoring.network_metrics import network_case_metrics
        self.input = self.original / "input.jsonl"
        self.cases = {case.case_id: case for case in case_reader.load_cases(str(self.input))}
        self.ids = self.protocol["case_ids"]
        require(list(self.cases) == self.ids,
                "原批次样本或顺序不一致。")
        self.groups = self.protocol["groups"]
        self.digest = digest
        self.score = network_case_metrics
        self.summarize = summarize
        self._rows = {}
        self._identities = {}

    def segments(self):
        assignments = {group: self.ids for group in self.groups}
        origin = Segment(self.original, self.protocol, assignments, self.protocol["parallel_groups"])
        siblings = []
        roots = (self.original.parent, self.original / RESUME_HISTORY)
        paths = (path for root in roots for path in root.glob("continuation_*/protocol.json"))
        for path in paths:
            # The manifest is published after the protocol and copied inputs.
            if not (path.parent / "frozen_files.json").is_file():
                continue
            plan = read_json(path)
            if plan.get("protocol") not in SEGMENT_PROTOCOLS or plan.get("original_batch") != str(self.original):
                continue
            siblings.append(read_segment(path.parent, self.original, self.protocol, plan))
        return [origin, *sorted(siblings, key=lambda segment: (segment.plan["created_at"], segment.directory.name))]

    def identity(self, segment, group):
        path = segment.directory / group / "run_identity.json"
        if path in self._identities:
            return self._identities[path]
        actual = read_json(path)
        spec = self.groups[group]
        case_ids = segment.assignments[group]
        expected = {
            "case_ids": case_ids,
            "cases_sha256": self.digest([asdict(self.cases[i]) for i in case_ids]),
            "input_sha256": self.protocol["input_sha256"],
            "code_sha256": self.model_hashes,
            "config": self.protocol["public_config"],
            "constraint_annotations": {},
            "mock": False,
            "split": "all",
            "require_reviewed": False,
            "retry_infrastructure": False,
            "workers": 1,
            "max_attempts": 1,
            "release_policy": self.protocol["common"]["release_policy"],
            "recursion_limit": int(self.protocol["public_config"]["RUN"]["recursion_limit"]),
            "simulated_user": "off",
            "member_transport": self.protocol["common"]["member_transport"],
            "evaluation_protocol": self.protocol["metric_protocol"],
            "task_success_conditions": self.protocol["task_success_conditions"],
            "live_progress": True,
            "batch_parallel_groups": segment.parallel_groups,
            **native.method_identity(spec, self.protocol["semantic_max_calls"]),
        }
        different = [key for key, value in expected.items() if actual.get(key) != value]
        require(not different, f"{segment.directory.name}/{group} 的运行身份不一致：{', '.join(different)}")
        identity = self.digest(actual), sha(path)
        self._identities[path] = identity
        return identity

    def collect(self, segments, *, revalidate=False):
        if revalidate:
            self._rows.clear()
            self._identities.clear()
        result = {group: {} for group in self.groups}
        for segment in segments:
            for group, ids in segment.assignments.items():
                for case_id in ids:
                    folder = segment.directory / group / "cases" / case_id
                    predictions = list((folder / "attempts").glob("*/prediction.json"))
                    if not predictions and (folder / "prediction.json").is_file():
                        # A worker may have committed and published between the two reads.
                        predictions = list((folder / "attempts").glob("*/prediction.json"))
                        require(predictions, f"缺少已发布预测的原生终止记录：{group}/{case_id}")
                    if not predictions:
                        continue
                    require(len(predictions) == 1, f"同一组的 {case_id} 存在两个终止记录。")
                    prediction = predictions[0]
                    require(case_id not in result[group], f"同一组的 {case_id} 存在两个终止记录。")
                    record = self._rows.get(prediction)
                    if record is None:
                        record = self.read_terminal(segment, group, case_id, prediction)
                        self._rows[prediction] = record
                    result[group][case_id] = record
        return result

    def read_terminal(self, segment, group, case_id, prediction):
        identity, identity_sha = self.identity(segment, group)
        provenance = read_json(prediction.parent / "provenance.json")
        number = provenance.get("attempt")
        allow_restart = segment.plan.get("resume_layout") == native.RESUME_LAYOUT
        require(provenance.get("run_identity_sha256") == identity
                and type(number) is int and number >= 1 and f"{number:04d}" == prediction.parent.name
                and (allow_restart or number == 1) and provenance.get("case_id") == case_id,
                f"原生终止记录身份校验失败：{segment.directory.name}/{group}/{case_id}")
        payload = prediction.read_bytes()
        prediction_sha = native.sha256(payload)
        published = prediction.parents[2] / "prediction.json"
        # A hard stop can leave the atomic first-attempt record ahead of its copy.
        require(not published.is_file() or sha(published) == prediction_sha,
                f"首尝试预测及发布副本内容不同：{group}/{case_id}")
        record = json.loads(payload)
        require(record.get("case_id") == case_id and "failure" in record and "final_behavior" in record,
                f"终止记录字段不完整：{group}/{case_id}")
        return TerminalRecord(self.score(self.cases[case_id], record),
                              prediction, segment.directory, prediction_sha, identity_sha)

    def remaining(self, records):
        return {group: missing for group, values in records.items()
                if (missing := [case_id for case_id in self.ids if case_id not in values])}

    def metrics(self, records, *, complete):
        return {group: self.summarize([values[i].metric for i in self.ids if i in values], len(self.ids), complete=complete)
                for group, values in records.items()}


class ArchivedSubsetCohort(Cohort):
    """Read a reduced historical cohort and its borrowed terminal records."""

    def __init__(self, selected):
        super().__init__(selected)
        subset = self.protocol["subset_resume"]
        require(self.protocol["protocol"] == native.PROVIDER_PROTOCOL and isinstance(subset, dict),
                "不支持该历史子批次协议。")
        recorded_parent = Path(subset["parent"])
        require(recorded_parent.is_absolute() and len(recorded_parent.parts) >= 3
                and ".." not in recorded_parent.parts, "历史父批次路径无效。")
        archive_root = self.original.parents[1]
        parent = (archive_root / recorded_parent.parent.name / recorded_parent.name).resolve()
        require(parent.is_relative_to(archive_root) and parent != self.original, "历史父批次路径无效。")
        require(sha(parent / "protocol.json") == subset["parent_protocol_sha256"], "历史父批次协议不一致。")
        self.parent = Cohort(parent)
        require(self.parent.original == parent and "subset_resume" not in self.parent.protocol,
                "历史父批次不是独立的原始批次。")
        shared_fields = ("protocol", "groups", "public_config", "source_sha256", "common",
                         "semantic_max_calls", "evaluation_definition_sha256", "task_success_conditions",
                         "metric_protocol")
        require(all(self.protocol[key] == self.parent.protocol[key] for key in shared_fields),
                "历史父子批次的冻结配置不一致。")

        selection_path = self.original.parent / "selection.json"
        controller_path = self.original.parent / "resume_experiment.py"
        require(sha(selection_path) == subset["selection_sha256"]
                and sha(controller_path) == subset["controller_sha256"], "历史子批次的抽样或控制器文件已变更。")
        selection = read_json(selection_path)
        selected_ids = set(self.ids)
        require(selection["parent_batch"] == str(recorded_parent)
                and selection["selected_sha256"] == self.protocol["input_sha256"]
                and selection["old_input_sha256"] == self.parent.protocol["input_sha256"]
                and selection["retained_ids"] == self.ids
                and self.ids == [case_id for case_id in self.parent.ids if case_id in selected_ids]
                and all(self.cases[case_id] == self.parent.cases[case_id] for case_id in self.ids),
                "历史子批次的样本与冻结抽样不一致。")

        self.assigned, self.retained = subset["assigned"], subset["retained"]
        for partition in (self.assigned, self.retained):
            require(isinstance(partition, dict) and partition.keys() == self.groups.keys(),
                    "历史子批次的组别分配不一致。")
        for group in self.groups:
            assigned, retained = self.assigned[group], self.retained[group]
            require(isinstance(assigned, list) and isinstance(retained, list)
                    and assigned == [case_id for case_id in self.ids if case_id not in retained]
                    and retained == [case_id for case_id in self.ids if case_id not in assigned],
                    f"历史子批次的样本分配不一致：{group}")

        recorded_original = recorded_parent.parents[1] / self.original.parent.name / self.original.name
        self.recorded_batches = {self.original: recorded_original, self.parent.original: recorded_parent}

    def segments(self):
        segments = super().segments()
        require(len(segments) == 1, "历史子批次包含意外的续跑段。")
        segments[0].assignments = self.assigned
        return segments

    def collect(self, segments, *, revalidate=False):
        complete = segments[0].state()["state"] == "complete"
        records = super().collect(segments, revalidate=revalidate)
        parent_records = self.parent.collect(self.parent.segments(), revalidate=revalidate)
        for group, retained in self.retained.items():
            for case_id in retained:
                case = self.original / group / "cases" / case_id
                require(case_id in parent_records[group], f"缺少历史父批次的终止记录：{group}/{case_id}")
                require(not (case / "prediction.json").is_file()
                        and not any((case / "attempts").glob("*/prediction.json")),
                        f"历史样本有两份终止记录：{group}/{case_id}")
                records[group][case_id] = parent_records[group][case_id]
        if complete:
            self.check_terminal_sources(records)
        return records

    def check_terminal_sources(self, records):
        sources = read_json(self.original / "terminal_sources.json")
        require(isinstance(sources, dict) and sources.keys() == records.keys(), "历史终止记录来源的组别不一致。")
        for group, values in records.items():
            require(isinstance(sources[group], dict) and values.keys() == set(self.ids)
                    and sources[group].keys() == values.keys(),
                    f"历史终止记录来源的样本不完整：{group}")
            for case_id, record in values.items():
                require(record.batch in self.recorded_batches, f"历史终止记录批次不一致：{group}/{case_id}")
                recorded_batch = self.recorded_batches[record.batch]
                provenance = record.provenance()
                provenance["batch"] = str(recorded_batch)
                provenance["prediction"] = str(recorded_batch / record.prediction.relative_to(record.batch))
                require(sources[group][case_id] == provenance, f"历史终止记录来源不一致：{group}/{case_id}")


def check_no_running(segments):
    """Find live native workers even when the original parent has died."""
    paths = {str(segment.directory) for segment in segments}
    parents = set()
    for segment in segments:
        state = segment.state()
        if state.get("state") == "running":
            parents.add(state.get("launcher_pid"))
    report = subprocess.run(["ps", "-axww", "-o", "pid=,command="], text=True, capture_output=True, check=False)
    require(report.returncode == 0, "无法核验原实验进程。")
    for line in report.stdout.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) != 2:
            continue
        pid, command = fields
        worker = any(marker in command for marker in (
            "/batch_worker.py ", "/run_continuation_worker.py ", "/continue_experiment.py "))
        with_path = any(f"--batch {path} " in command + " " or f"{path}/continue_experiment.py " in command + " "
                        for path in paths)
        parent = int(pid) in parents and any(marker in command for marker in (
            "/batch_runner.py", "/resume_experiment.py", "/continue_experiment.py"))
        if (worker and with_path) or parent:
            raise ValueError(f"已存在该实验的运行进程（PID {pid}）。可使用 --watch 查看累计进度。")
