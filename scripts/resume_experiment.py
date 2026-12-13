"""Continue an ERAINet experiment from the terminal records in its saved output."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

import batch_runner as native
from batch_records import (
    ArchivedSubsetCohort, Cohort, RESUME_PROTOCOL, check_no_running, origin_path, read_json,
)
from terminal_progress import TERMINAL_STATES, TerminalProgress, read_json as read_progress


WORKTREE = Path(__file__).resolve().parents[1]


def latest_run(output_root):
    candidates = []
    for path in output_root.glob("*/protocol.json"):
        batch = path.parent
        if not (batch / "frozen_files.json").is_file():
            continue
        if read_json(path).get("protocol") != native.ERAINET_PROTOCOL:
            continue
        state = read_json(batch / "batch_state.json")
        if state.get("state") == "prepared":
            continue
        started = datetime.fromisoformat(state.get("resumed_at") or state.get("started_at") or state["updated_at"])
        candidates.append((started.timestamp(), batch.name, batch))
    if not candidates:
        raise ValueError("没有找到已启动且支持续跑的批次。可以用 --resume 指定目录。")
    return max(candidates)[2]


def in_place_checkpoint(cohort, assignments, records):
    stamp = datetime.now(native.SHANGHAI).strftime("%Y%m%d_%H%M%S_%f")
    numbers = {}
    for group, case_ids in assignments.items():
        cases = cohort.original / group / "cases"
        numbers[group] = {case_id: 1 + len(list((cases / case_id / "attempts").glob("[0-9]*")))
                          for case_id in case_ids}
    return {
        "assignments": assignments, "attempt_numbers": numbers,
        "preserved_counts": {group: len(values) for group, values in records.items()},
        "details_link": f"logs/resume_{stamp}.json",
    }


class CumulativeProgress(TerminalProgress):
    def __init__(self, cohort, directory, *, watcher=False):
        super().__init__(directory, cohort.protocol, watcher=watcher, cumulative=True)
        self.cohort = cohort
        self.snapshots = {}

    def poll(self, state, force=False, *, segments=None):
        segments = self.cohort.segments() if segments is None else segments
        active = segments[-1]
        records = self.cohort.collect(segments)
        metrics = self.cohort.metrics(records, complete=state.get("state") == "complete")
        checkpoint = read_progress(self.batch / state["last_resume"]) if state.get("last_resume") else {}
        preserved = checkpoint.get("preserved_counts", {})
        groups = {}
        for group, values in records.items():
            assigned = active.assignments.get(group, [])
            entry = state["groups"].get(group, {})
            phase_done = (len(values) - preserved[group] if group in preserved
                          else sum(case_id in values for case_id in assigned))
            groups[group] = {**entry, "eta_completed_cases": phase_done}
            if len(values) == len(self.cohort.ids) and group not in active.assignments:
                groups[group]["state"] = "complete"
            coverage = metrics[group]["coverage"]
            live = read_progress(active.directory / group / "live_progress.json") if assigned else {}
            self.snapshots[group] = {**live, "completed_cases": len(values), "coverage": coverage,
                                     "normal_completed_cases": coverage["n_V"], "failed_cases": coverage["n_failed"],
                                     "diagnostic_metrics": metrics[group]}
        super().poll({**state, "groups": groups}, force=force)

    def _snapshot(self, group):
        return self.snapshots[group]

    def _final_summary(self, group, snapshot):
        return snapshot["diagnostic_metrics"]


def watch(selected, *, once=False, interval=2):
    original = origin_path(selected)
    protocol = read_json(original / "protocol.json")
    cohort_type = ArchivedSubsetCohort if "subset_resume" in protocol else Cohort
    cohort = cohort_type(original)
    view = CumulativeProgress(cohort, cohort.original, watcher=True)
    print(f"原批次 {cohort.original}\n正在查看累计进度，Ctrl+C 关闭查看。", flush=True)
    while True:
        segments = cohort.segments()
        original = segments[0].state()
        state = original if original["state"] == "complete" else segments[-1].state()
        view.poll(state, force=once or state["state"] in TERMINAL_STATES, segments=segments)
        if once or state["state"] in TERMINAL_STATES:
            return 0
        time.sleep(interval)


def write_results(cohort, batch, plan, *, details_link=None):
    segments = cohort.segments()
    records = cohort.collect(segments, revalidate=True)
    remaining = cohort.remaining(records)
    if remaining:
        return False
    metrics = cohort.metrics(records, complete=True)
    sources, rows, groups = {}, {}, []
    for group, values in records.items():
        sources[group] = {case_id: values[case_id].provenance() for case_id in cohort.ids}
        rows[group] = {case_id: record.metric for case_id, record in values.items()}
        contributors = {record.batch for record in values.values()}
        groups.append({"id": group, **cohort.groups[group], "source_mode": "checkpointed_run",
                       "source": str(cohort.original / group), "native_metrics": metrics[group],
                       "segments": [str(segment.directory / group) for segment in segments
                                    if segment.directory in contributors]})
    native.write_json(batch / "terminal_sources.json", sources)
    continuation = {
        "protocol": RESUME_PROTOCOL, "original_batch": str(cohort.original),
        "original_protocol_sha256": cohort.protocol_hash,
        "original_protocol_link": "protocol.json",
        "details_link": details_link or plan["details_link"],
        "preserved_cases": sum(plan["preserved_counts"].values()),
        "new_cases": sum(map(len, plan["assignments"].values())),
        "sources_file": "terminal_sources.json",
    }
    native.write_comparison(batch, cohort.protocol, groups, rows, continuation=continuation, recover=True)
    return True


def print_plan(cohort, segments, records):
    print(f"原批次 {cohort.original}")
    if segments[0].state()["state"] == "complete":
        print("状态 complete")
    else:
        print(f"状态 {segments[-1].state()['state']}")
    for group, values in records.items():
        print(f"  {group} 累计 {len(values)}/{len(cohort.ids)}，待跑 {len(cohort.ids) - len(values)}")
    print(f"合计 {sum(map(len, records.values()))}/{cohort.protocol['planned_attempts']}", flush=True)


def existing_report(segments):
    origin = segments[0]
    report = origin.directory / "results.md"
    if (origin.state()["state"] == "complete" and report.is_file()
            and (origin.directory / "comparison.json").is_file()):
        return report


def resume(selected=None, *, dry_run=False):
    selected = selected or latest_run(native.repository_root(WORKTREE) / "outputs")
    if read_json(selected / "protocol.json").get("protocol") != native.ERAINET_PROTOCOL:
        raise ValueError("Historical batches belong to the source TAPay project")
    cohort = Cohort(selected)
    segments = cohort.segments()
    records = cohort.collect(segments)
    print_plan(cohort, segments, records)
    if dry_run:
        return 0
    assignments = cohort.remaining(records)
    if not assignments and (report := existing_report(segments)) is not None:
        print(f"实验已完成。累计结果见 {report}", flush=True)
        return 0

    native.require_current_layout(cohort.source_root)
    check_no_running(segments)
    from language_models.endpoint_lease import provider_lease
    batch = cohort.original
    with provider_lease(cohort.protocol["public_config"]):
        segments = cohort.segments()
        check_no_running(segments)
        records = cohort.collect(segments, revalidate=True)
        assignments = cohort.remaining(records)
        if not assignments and (report := existing_report(segments)) is not None:
            print(f"实验已完成。累计结果见 {report}", flush=True)
            return 0
        if assignments:
            native.validate_prepared(batch)
            if cohort.protocol.get("provider_metrics_file"):
                from language_models.chat_client import require_provider_key
                require_provider_key(native.batch_config(batch, cohort.protocol)["LLM"])
        print(f"在原批次目录继续 {batch}", flush=True)
        view = CumulativeProgress(cohort, batch)
        worktree = Path(cohort.source["worktree"])
        plan = in_place_checkpoint(cohort, assignments, records)
        code = native.run_groups(batch, cohort.protocol, worktree, view,
                                 lambda _: write_results(cohort, batch, plan), checkpoint=plan)
    if code == 0:
        print(f"累计结果见 {batch / 'results.md'}", flush=True)
    else:
        print(f"记录已保存。确认通信或运行环境恢复后可用 --resume {batch} 接续。", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=False)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        with native.interrupt_on_termination():
            return resume(args.resume, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("续跑已中断。可再次使用 --resume 接续。", flush=True)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"续跑无法继续。{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
