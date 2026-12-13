#!/usr/bin/env python3
"""ERAINet experiment entry for new runs, continuation, and read-only progress.

No arguments show help; execution is explicit.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from batch_records import SEGMENT_PROTOCOLS
from batch_runner import BATCH_PROTOCOLS, MODES, current_groups
from terminal_progress import read_json, watch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", type=Path, metavar="BATCH", help="Watch cumulative progress without running models")
    mode.add_argument("--prepare", action="store_true", help="Freeze a fresh batch without running models")
    mode.add_argument("--execute", action="store_true", help="Start an explicit --batch prepared in ERAINet")
    mode.add_argument("--resume", nargs="?", const="", metavar="BATCH",
                      help="Continue a saved batch (default: most recently started supported batch)")
    parser.add_argument("--batch", type=Path, help="Prepared batch to start; requires --execute")
    parser.add_argument("--input", type=Path, help="Explicit NetPolicyShift JSONL input for --prepare")
    parser.add_argument("--group", choices=current_groups(Path(__file__).resolve().parents[1]),
                        help="Run one preset; default preparation uses the five current comparison groups")
    parser.add_argument("--config-llm", type=Path, help="Model configuration for a new batch")
    parser.add_argument("--llm-mode", choices=MODES, help="Override the model configuration's default mode")
    parser.add_argument("--output-root", type=Path, help="Destination for a new batch")
    parser.add_argument("--dry-run", action="store_true", help="With --resume, show remaining cases without writing or running")
    parser.add_argument("--once", action="store_true", help="With --watch, show one snapshot")
    args = parser.parse_args(argv)
    if args.batch and not args.execute:
        parser.error("--batch requires --execute; use --watch BATCH for read-only viewing")
    if args.execute and not args.batch:
        parser.error("--execute requires an explicit --batch created with --prepare")
    if args.prepare and not args.input:
        parser.error("--prepare requires an explicit --input")
    if any((args.input, args.group, args.config_llm, args.llm_mode, args.output_root)) and not args.prepare:
        parser.error("Input, group, provider and output options require --prepare")
    if args.dry_run and args.resume is None:
        parser.error("--dry-run requires --resume")
    if args.once and not args.watch:
        parser.error("--once requires --watch")
    if args.watch:
        try:
            protocol = read_json(args.watch / "protocol.json").get("protocol")
            if protocol in BATCH_PROTOCOLS | SEGMENT_PROTOCOLS:
                from resume_experiment import watch as watch_cumulative
                return watch_cumulative(args.watch, once=args.once)
            if args.once:
                return watch(args.watch, once=True)
            return watch(args.watch)
        except KeyboardInterrupt:
            print("Watcher closed; the experiment was not stopped.", flush=True)
            return 130
        except (OSError, ValueError, KeyError) as error:
            print(f"无法读取进度。{error}", file=sys.stderr)
            return 2
    if not args.prepare and not args.execute and args.resume is None:
        parser.print_help()
        return 0
    launcher = Path(__file__).resolve().with_name(
        "resume_experiment.py" if args.resume is not None else "batch_runner.py")
    command = [sys.executable, "-u", str(launcher)]
    for name in ("batch", "input", "config_llm", "output_root", "resume"):
        value = getattr(args, name)
        if value:
            command += [f"--{name.replace('_', '-')}", str(Path(value).resolve())]
    if args.group:
        command += ["--group", args.group]
    if args.llm_mode:
        command += ["--llm-mode", args.llm_mode]
    if args.dry_run:
        command.append("--dry-run")
    if args.execute:
        command.append("--execute")
    if args.execute or (args.resume is not None and not args.dry_run):
        print("Foreground experiment. Full logs stay inside the batch directory.", flush=True)
    # Replace this process so Ctrl+C and SIGTERM reach the launcher's existing
    # managed-child cleanup directly, including signals sent to this PID only.
    os.chdir(launcher.parents[1])
    os.execv(sys.executable, command)


if __name__ == "__main__":
    raise SystemExit(main())
