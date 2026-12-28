#!/usr/bin/env python3
"""Minimal closed-loop example wiring MidRobo-27B (vLLM) to EpisodeRunner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from midrobo import EmbodimentSpec, EpisodeRunner, MockRobotAdapter

DATA_DIR = Path(__file__).resolve().parent / "data"


def query_vllm(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    thinking: bool,
    temperature: float,
    max_tokens: int,
) -> str:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="EMPTY")
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
    )
    msg = resp.choices[0].message
    content = msg.content or ""
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if reasoning and "<think>" not in content.lower():
        return f"<think>\n{reasoning.strip()}\n</think>\n{content}"
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal MidRobo-27B -> EpisodeRunner bridge.")
    parser.add_argument("--base-url", default=None, help="Live vLLM OpenAI-compatible URL. Omit for offline dry-run.")
    parser.add_argument("--model", default="midrobo", help="Served model name for live vLLM mode.")
    parser.add_argument("--image", type=Path, default=None, help="Optional RGB image path for live vLLM mode.")
    parser.add_argument(
        "--task",
        default="Write blue 'Mid' on the whiteboard with the left arm, then park the arm.",
        help="Task instruction.",
    )
    parser.add_argument("--thinking", action="store_true", help="Enable <think> reasoning mode.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens.")
    parser.add_argument("--max-turns", type=int, default=5, help="Maximum closed-loop turns.")
    args = parser.parse_args()

    robot = MockRobotAdapter(arms=("L", "R"))
    embodiment = EmbodimentSpec(robot_id="dual_arm_tabletop", arms=("L", "R"))
    runner = EpisodeRunner(
        robot,
        embodiment=embodiment,
        thinking=args.thinking,
        max_turns=args.max_turns,
        max_actions_per_turn=64,
        max_images=20,
        tool_message_mode="openai_user" if args.base_url else "tool",
    )

    images = {"head": args.image} if args.image is not None else None
    messages = runner.reset(args.task, cameras=("head",), images=images)

    if args.base_url:
        for _ in range(args.max_turns):
            raw_reply = query_vllm(
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                thinking=args.thinking,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            turn = runner.step(raw_reply)
            print(
                f"[Turn {turn.turn:02d}] ok={turn.ok} actions={turn.action_count} "
                f"done={turn.done_called} err={turn.error}"
            )
            if turn.terminated or turn.truncated:
                break
            messages = runner.get_messages()
    else:
        demo = json.loads((DATA_DIR / "real_midrobo_02_timeline.json").read_text(encoding="utf-8"))
        turn = runner.step(demo["turns"][0]["code"])
        print(
            f"[OK] Offline dry-run Turn 1: ok={turn.ok} actions={turn.action_count} "
            f"strokes={robot.stroke_count} done={turn.done_called}"
        )

    print(f"     Telemetry: {json.dumps(runner.telemetry(), ensure_ascii=False)}")
    print(f"     Final state: {json.dumps(robot.state(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
