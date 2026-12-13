#!/usr/bin/env python3
"""Read-only experiment progress for the terminal."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys
import time
import unicodedata

PROGRESS_PROTOCOL = "terminal-progress-v1"
METRIC_PROTOCOL = "evaluation-nine-metrics-v1"
TERMINAL_STATES = {"complete", "incomplete", "interrupted", "transport_failed", "failed"}
METRICS = ("accuracy", "precision", "recall", "f1", "tsr", "fer", "ncr")
LABELS = ("Acc", "P", "R", "F1", "TSR", "FER(down)", "NCR")


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def timestamp(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "--"
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def percentage(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return "N/A"
    return f"{value * 100:.1f}%"


def clip(text, width):
    result, used = [], 0
    for character in str(text):
        if unicodedata.category(character).startswith("C"):
            continue
        size = 2 if unicodedata.east_asian_width(character) in ("W", "F") else 1
        if used + size > width:
            break
        result.append(character)
        used += size
    return "".join(result)


class TerminalProgress:
    """Rendering never changes batch files, scores, model calls, or child lifecycle."""

    def __init__(self, batch, protocol, *, stream=None, clock=None, heartbeat=10, watcher=False,
                 cumulative=False):
        self.batch = Path(batch)
        self.protocol = protocol
        self.stream = stream if stream is not None else sys.stdout
        self.clock = clock or time.time
        self.heartbeat = heartbeat
        self.watcher = watcher
        self.cumulative = cumulative
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.last_render = -math.inf
        self.last_signature = None
        self.last_height = 0

    def _snapshot(self, group):
        snapshot = read_json(self.batch / group / "live_progress.json")
        if (self.protocol.get("metric_protocol") != METRIC_PROTOCOL
                or snapshot.get("metric_protocol") != METRIC_PROTOCOL
                or snapshot.get("progress_protocol") != PROGRESS_PROTOCOL):
            return {}
        total = self.protocol.get("cases_per_group", len(self.protocol.get("case_ids", [])))
        done = snapshot.get("completed_cases")
        if snapshot.get("total_cases") != total or not isinstance(done, int) or not 0 <= done <= total:
            return {}
        return snapshot

    def _final_summary(self, group, snapshot):
        return read_json(self.batch / group / "metrics_summary.json")

    def _lines(self, state):
        now = self.clock()
        status = str(state.get("state", "unknown"))
        running = status in {"running", "prepared"}
        final = status == "complete"
        diagnostic = (running or self.cumulative) and self.protocol.get("metric_protocol") == METRIC_PROTOCOL
        groups = self.protocol.get("group_order") or list(self.protocol.get("groups", {}))
        planned = self.protocol.get("cases_per_group", len(self.protocol.get("case_ids", [])))
        start = timestamp(state.get("started_at"))
        finish = timestamp(state.get("finished_at"))
        elapsed = (finish if finish is not None else now) - start if start is not None else None
        lines = [f"ERAINet experiment | state={status} elapsed={duration(elapsed)} | {self.batch.name}"]
        if final:
            lines.append("累计最终指标（全部样本已结束）" if self.cumulative
                         else "FINAL metrics: complete batch; native results validated by launcher.")
        elif self.cumulative:
            lines.append("累计阶段指标。NCR 在全部样本结束并汇总后显示。")
        elif diagnostic:
            lines.append("DIAGNOSTIC: completed prefix only, NOT final scores. NCR awaits full completion.")
        else:
            lines.append("Progress only. Final metrics withheld for stopped/incomplete or legacy batches.")
        signature = [status]
        total_done = 0
        for group in groups:
            entry = state.get("groups", {}).get(group, {})
            snapshot = self._snapshot(group)
            done = snapshot.get("completed_cases", entry.get("completed_cases", 0))
            done = done if isinstance(done, int) and 0 <= done <= planned else 0
            total_done += done
            normal = snapshot.get("normal_completed_cases", "--")
            failed = snapshot.get("failed_cases", "--")
            phase = str(entry.get("state", snapshot.get("phase", "not_started")))
            active = snapshot.get("active_case_id") if running and phase in {"running", "launching"} else None
            active_start = timestamp(snapshot.get("active_started_at")) if active else None
            guard = state.get("transport_guard", {}).get(group, {})
            if not active and running and phase == "running":
                active = guard.get("last_case_id")
            group_start = timestamp(entry.get("started_at")) or timestamp(snapshot.get("started_at"))
            group_end = timestamp(entry.get("finished_at"))
            group_elapsed = (group_end if group_end is not None else now) - group_start if group_start is not None else None
            eta_done = entry.get("eta_completed_cases", done)
            eta = group_elapsed / eta_done * (planned - done) if group_elapsed is not None and eta_done and running else None
            errors = guard.get("consecutive_errors", 0)
            error_total = guard.get("total_errors", 0)
            last = snapshot.get("last_case") or {}
            last_result = last.get("failure") or last.get("behavior") or "--"
            lines.append(f"{group:<12} {done:3}/{planned:<3} normal={str(normal):>3} failed={str(failed):>3} "
                         f"case={active or '--'} t={duration(now - active_start if active_start else None)}")
            lines.append(f"  state={phase} time={duration(group_elapsed)} ETA~{duration(eta)} "
                         f"net_err={errors}/{error_total} last={last_result}")
            values = {}
            coverage = snapshot.get("coverage") or {}
            if final:
                summary = self._final_summary(group, snapshot)
                if summary.get("metric_protocol") == METRIC_PROTOCOL:
                    values = summary
                    coverage = summary.get("coverage") or coverage
            elif diagnostic:
                values = snapshot.get("diagnostic_metrics", {})
            if values:
                tokens = []
                for key, label in zip(METRICS, LABELS):
                    value = "pending" if key == "ncr" and not final else percentage(values.get(key))
                    tokens.append(f"{label}={value}")
                # Keep rows readable on ordinary 100-column terminals.
                lines.append("  " + "  ".join(tokens[:5]))
                lines.append("  " + "  ".join(tokens[5:]) + f"  V/A={normal}/{planned} "
                             f"T={coverage.get('n_V_intersect_T', '--')} "
                             f"FER_n={coverage.get('fer_reference_nonexecution', '--')}")
            signature.append((group, done, normal, failed, active, phase, errors, error_total,
                              last.get("case_id"), last.get("failure")))
        cancellation = "closes watcher only" if self.watcher else "stops experiment"
        lines.append(f"Total finished: {total_done}/{planned * len(groups)} | Logs: batch/logs/ | Ctrl+C {cancellation}")
        failure = state.get("transport_failure", {}).get("reason")
        if failure:
            lines.append("STOP: " + str(failure))
        return lines, repr(signature)

    def poll(self, state, force=False):
        try:
            lines, signature = self._lines(state)
            now = self.clock()
            if not force and not self.tty and signature == self.last_signature and now - self.last_render < self.heartbeat:
                return
            terminal_size = shutil.get_terminal_size((120, 24))
            width = max(60, terminal_size.columns - 1)
            if self.tty and self.last_height:
                self.stream.write(f"\x1b[{self.last_height}F\x1b[0J")
            self.stream.write("\n".join(clip(line, width) for line in lines) + "\n")
            self.stream.flush()
            self.last_height = len(lines) if len(lines) < terminal_size.lines else 0
            self.last_signature, self.last_render = signature, now
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            # Observability must never terminate or alter the experiment.
            return

    def clear(self):
        """Leave the cursor at the panel origin before a launcher status line."""
        if self.tty and self.last_height:
            self.stream.write(f"\x1b[{self.last_height}F\x1b[0J")
            self.stream.flush()
        self.last_height = 0

    def finish(self, state):
        self.poll(state, force=True)
        self.last_height = 0


def watch(batch, *, once=False, interval=2):
    batch = Path(batch).resolve()
    protocol = read_json(batch / "protocol.json")
    if not protocol or not protocol.get("groups") or not (batch / "batch_state.json").is_file():
        raise ValueError("Expected a batch with protocol.json and batch_state.json")
    view = TerminalProgress(batch, protocol, watcher=True)
    print("Read-only watcher; Ctrl+C closes this watcher only, not the experiment.", flush=True)
    while True:
        state = read_json(batch / "batch_state.json")
        if state:
            view.poll(state)
        if once or state.get("state") in TERMINAL_STATES:
            view.finish(state)
            return 0
        time.sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True, help="Read-only watch of an existing batch")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    try:
        return watch(args.batch, once=args.once, interval=args.interval)
    except KeyboardInterrupt:
        print("Watcher closed; experiment lifecycle unchanged.", flush=True)
        return 130
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
