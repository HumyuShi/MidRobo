#!/usr/bin/env python3
"""Replay recorded physical dual-arm MidRobo rollouts via MockRobotAdapter."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

from midrobo import MockRobotAdapter, build_namespace, exec_code

DATA_DIR = Path(__file__).resolve().parent / "data"


def replay_timeline(path: Path, *, verbose: bool = False) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    robot = MockRobotAdapter(arms=("L", "R"))
    ns = build_namespace(robot)

    for entry in data["turns"]:
        before = len(robot.action_log)
        if verbose:
            exec_code(entry["code"], ns)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                exec_code(entry["code"], ns)
        delta_actions = len(robot.action_log) - before
        if verbose:
            print(
                f"  [{data['stem']}] Turn {entry['turn']:02d}: "
                f"{delta_actions:2d} actions | done={robot.done_called} | {entry['phase']}"
            )

    print(
        f"[OK] {data['stem']}: replayed {len(data['turns'])}/{data['total_turns']} turns, "
        f"{len(robot.action_log)} adapter actions (recorded: {data['total_actions']}), "
        f"strokes={robot.stroke_count}, done={robot.done_called}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay recorded MidRobo real-robot rollouts.")
    parser.add_argument(
        "--which",
        choices=("all", "whiteboard", "handover"),
        default="all",
        help="Which recorded rollout to replay (default: all).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-turn action counts.")
    args = parser.parse_args()

    targets: list[Path] = []
    if args.which in ("all", "whiteboard"):
        targets.append(DATA_DIR / "real_midrobo_02_timeline.json")
    if args.which in ("all", "handover"):
        targets.append(DATA_DIR / "real_midrobo_01_timeline.json")

    for path in targets:
        replay_timeline(path, verbose=args.verbose)


if __name__ == "__main__":
    main()
