"""Native child entry point for a batch holding the provider lease."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def load_launcher():
    worktree = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("h2_five_launcher", worktree / "scripts/batch_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def authorize(batch, group, launcher):
    protocol = launcher.validate_prepared(batch)
    if group not in protocol["groups"] or group not in protocol["commands"]:
        raise ValueError("Worker group is outside frozen matrix")
    state = launcher.require_parent(batch, group)
    command = protocol["commands"][group]
    if Path(command[2]).resolve() != Path(__file__).resolve():
        raise ValueError("Worker entry point differs from frozen source")
    if protocol.get("resume_layout") == launcher.RESUME_LAYOUT and state.get("last_resume"):
        arguments = protocol["native_arguments"]
        return {**protocol, "native_arguments": {**arguments, group: [*arguments[group], "--resume"]}}
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--group", required=True)
    selected = parser.parse_args()
    launcher = load_launcher()
    protocol = authorize(selected.batch.resolve(), selected.group, launcher)
    return launcher.run_assigned(protocol["native_arguments"][selected.group], protocol["parallel_groups"],
                                 protocol["public_config"])


if __name__ == "__main__":
    raise SystemExit(main())
