"""Multi-turn EpisodeRunner and TurnResult for closed-loop control and post-training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from midrobo.adapter import ActionReceipt, RobotAdapter
from midrobo.protocol import (
    EmbodimentSpec,
    build_namespace,
    build_system_prompt,
    build_tool_message,
    build_user_message,
    encode_image_data_url,
    exec_code_captured,
    extract_code,
    trim_image_history,
)


class ActionBudgetExceededError(RuntimeError):
    pass


class _GuardedRobotProxy:
    _ACTION_METHODS = frozenset(
        {"move", "move_both", "delta", "open", "close", "stroke", "descend_until_contact", "done"}
    )

    def __init__(self, robot: RobotAdapter, *, max_actions: int) -> None:
        self._robot = robot
        self._max_actions = max_actions
        self.turn_actions = 0
        self.turn_receipts: list[dict[str, Any]] = []

    def reset_turn(self) -> None:
        self.turn_actions = 0
        self.turn_receipts = []

    def _record_result(self, res: Any) -> Any:
        if isinstance(res, ActionReceipt):
            self.turn_receipts.append(res.to_dict())
        elif isinstance(res, tuple):
            for item in res:
                if isinstance(item, ActionReceipt):
                    self.turn_receipts.append(item.to_dict())
        return res

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._robot, name)
        if name not in self._ACTION_METHODS or not callable(attr):
            return attr

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            self.turn_actions += 1
            if self._max_actions > 0 and self.turn_actions > self._max_actions:
                raise ActionBudgetExceededError(
                    f"Exceeded max_actions_per_turn ({self._max_actions}) in a single turn"
                )
            return self._record_result(attr(*args, **kwargs))

        return _wrapped


def _resolve_image_url(item: str | Path) -> str:
    if isinstance(item, Path) or (
        isinstance(item, str)
        and not item.startswith(("http://", "https://", "data:image/"))
        and Path(item).exists()
    ):
        return encode_image_data_url(item)
    return str(item)


def _pair_cameras_and_images(
    cameras: Sequence[str],
    images: Mapping[str, str | Path] | Sequence[str | Path] | None,
) -> list[tuple[str | None, str | Path]]:
    if not images:
        return []
    if isinstance(images, Mapping):
        if cameras:
            pairs: list[tuple[str | None, str | Path]] = []
            seen: set[str] = set()
            for cam in cameras:
                if cam in images:
                    pairs.append((cam, images[cam]))
                    seen.add(cam)
            for cam, img in images.items():
                if cam not in seen:
                    pairs.append((str(cam), img))
            return pairs
        return [(str(cam), img) for cam, img in images.items()]

    img_list = list(images)
    if cameras and len(cameras) == len(img_list):
        return [(str(cam), img) for cam, img in zip(cameras, img_list)]
    return [(None, img) for img in img_list]


def _append_text(blocks: list[dict[str, Any]], text: str) -> None:
    if not text:
        return
    if blocks and blocks[-1].get("type") == "text":
        blocks[-1]["text"] += text
    else:
        blocks.append({"type": "text", "text": text})


def _interleave_multimodal_content(
    *,
    prefix_text: str,
    cameras: Sequence[str],
    images: Mapping[str, str | Path] | Sequence[str | Path] | None,
    suffix_text: str,
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    _append_text(blocks, prefix_text)
    for cam_name, img_item in _pair_cameras_and_images(cameras, images):
        if cam_name:
            _append_text(blocks, f"[cam:{cam_name}]")
        blocks.append({"type": "image_url", "image_url": {"url": _resolve_image_url(img_item)}})
    _append_text(blocks, suffix_text)
    return blocks


@dataclass
class TurnResult:
    turn: int
    raw_reply: str
    thinking: str
    code: str
    ok: bool
    stdout: str
    last_expr: Any
    error: str | None
    traceback: str | None
    parse_error: bool
    action_count: int
    receipts: list[dict[str, Any]]
    state: dict[str, Any]
    reward: float
    success: bool
    done_called: bool
    terminated: bool
    truncated: bool
    tool_message: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)


class EpisodeRunner:
    """Multi-turn closed-loop runner with timeout, action-budget, and image-window guards."""

    def __init__(
        self,
        robot: RobotAdapter,
        *,
        embodiment: EmbodimentSpec | None = None,
        thinking: bool = False,
        max_turns: int = 20,
        max_actions_per_turn: int = 64,
        max_images: int = 20,
        turn_timeout_s: float | None = 10.0,
        include_api_reference: bool = False,
        tool_message_mode: str = "tool",
    ) -> None:
        if tool_message_mode not in {"tool", "openai_user"}:
            raise ValueError(
                f"tool_message_mode must be 'tool' or 'openai_user', got {tool_message_mode!r}"
            )
        self.robot = robot
        self.embodiment = embodiment
        self.thinking = thinking
        self.max_turns = max_turns
        self.max_actions_per_turn = max_actions_per_turn
        self.max_images = max_images
        self.turn_timeout_s = turn_timeout_s
        self.include_api_reference = include_api_reference
        self.tool_message_mode = tool_message_mode

        self._proxy = _GuardedRobotProxy(robot, max_actions=max_actions_per_turn)
        self.namespace: dict[str, Any] = {}
        self.messages: list[dict[str, Any]] = []
        self.history: list[TurnResult] = []
        self.turn_idx: int = 0
        self._cumulative_reward: float = 0.0

    def reset(
        self,
        task: str,
        *,
        seed: int | None = None,
        cameras: Sequence[str] = (),
        images: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
    ) -> list[dict[str, Any]]:
        init_state = self.robot.reset(task=task, seed=seed)
        self._proxy = _GuardedRobotProxy(self.robot, max_actions=self.max_actions_per_turn)
        self.namespace = build_namespace(self._proxy)
        self.history = []
        self.turn_idx = 0
        self._cumulative_reward = 0.0

        cam_names = tuple(cameras) or (
            tuple(images.keys()) if isinstance(images, Mapping) else ()
        )
        system_prompt = build_system_prompt(
            thinking=self.thinking,
            include_api_reference=self.include_api_reference,
        )
        if images:
            prefix = (self.embodiment.format_block() + "\n") if self.embodiment is not None else ""
            body_text = build_user_message(
                task,
                embodiment=None,
                cameras=(),
                state=init_state,
                include_image_placeholders=False,
            )
            user_content: Any = _interleave_multimodal_content(
                prefix_text=prefix,
                cameras=cam_names,
                images=images,
                suffix_text="\n" + body_text,
            )
        else:
            user_content = build_user_message(
                task,
                embodiment=self.embodiment,
                cameras=cam_names,
                state=init_state,
                include_image_placeholders=True,
            )

        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        return self.get_messages()

    def step(
        self,
        model_reply: str,
        *,
        next_images: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
        cameras: Sequence[str] = (),
    ) -> TurnResult:
        if not self.messages:
            raise RuntimeError("EpisodeRunner.reset(task) must be called before step()")

        self.turn_idx += 1
        self._proxy.reset_turn()
        parsed = extract_code(model_reply)

        parse_error = not bool(parsed.code.strip())
        if parse_error:
            exec_ok = False
            stdout = ""
            last_expr = None
            err_msg: str | None = "EmptyCodeError: Model reply contained no executable Python code"
            tb_str: str | None = None
        else:
            res = exec_code_captured(
                parsed.code,
                self.namespace,
                timeout_s=self.turn_timeout_s,
            )
            exec_ok = res.ok
            stdout = res.stdout
            last_expr = res.last_expr
            err_msg = res.error
            tb_str = res.traceback
            if res.error_type == "SyntaxError":
                parse_error = True

        failed_receipts = [r for r in self._proxy.turn_receipts if not r.get("ok", True)]
        if exec_ok and failed_receipts and not err_msg:
            exec_ok = False
            err_msg = "; ".join(
                str(r.get("err") or f"{r.get('op')} failed") for r in failed_receipts
            )

        obs = self.robot.get_observations()
        state = obs.get("state", self.robot.state())
        obs_images = next_images if next_images is not None else obs.get("images")
        cam_names = tuple(cameras) or (
            tuple(obs_images.keys()) if isinstance(obs_images, Mapping) else ()
        )

        reward, success, metrics = self.robot.compute_reward()
        self._cumulative_reward += float(reward)
        done_called = bool(self.robot.done_called)
        terminated = bool(done_called or success)
        truncated = bool((not terminated) and (self.turn_idx >= self.max_turns))

        raw_tool_msg = build_tool_message(
            arms_state=state,
            ok=exec_ok,
            cameras=() if obs_images else cam_names,
            error=err_msg,
            stdout=stdout.strip() or None,
            include_image_placeholders=not bool(obs_images),
        )
        receipt_text = raw_tool_msg["content"]
        if obs_images:
            if self.tool_message_mode == "openai_user":
                tool_msg: dict[str, Any] = {
                    "role": "user",
                    "content": _interleave_multimodal_content(
                        prefix_text="<tool_response>\n",
                        cameras=cam_names,
                        images=obs_images,
                        suffix_text=f"\n{receipt_text}\n</tool_response>",
                    ),
                }
            else:
                tool_msg = {
                    "role": "tool",
                    "content": _interleave_multimodal_content(
                        prefix_text="",
                        cameras=cam_names,
                        images=obs_images,
                        suffix_text=f"\n{receipt_text}",
                    ),
                }
        else:
            if self.tool_message_mode == "openai_user":
                tool_msg = {
                    "role": "user",
                    "content": f"<tool_response>\n{receipt_text}\n</tool_response>",
                }
            else:
                tool_msg = raw_tool_msg

        clean_content = (
            parsed.code
            if (parsed.thinking or "<think>" in model_reply.lower())
            else model_reply
        )
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": clean_content,
        }
        if parsed.thinking:
            assistant_msg["reasoning_content"] = parsed.thinking

        self.messages.append(assistant_msg)
        self.messages.append(tool_msg)
        self.messages = trim_image_history(self.messages, max_images=self.max_images)

        result = TurnResult(
            turn=self.turn_idx,
            raw_reply=model_reply,
            thinking=parsed.thinking,
            code=parsed.code,
            ok=exec_ok,
            stdout=stdout,
            last_expr=last_expr,
            error=err_msg,
            traceback=tb_str,
            parse_error=parse_error,
            action_count=self._proxy.turn_actions,
            receipts=list(self._proxy.turn_receipts),
            state=state,
            reward=float(reward),
            success=bool(success),
            done_called=done_called,
            terminated=terminated,
            truncated=truncated,
            tool_message=tool_msg,
            metrics=dict(metrics),
        )
        self.history.append(result)
        return result

    def get_messages(self) -> list[dict[str, Any]]:
        return trim_image_history(self.messages, max_images=self.max_images)

    def telemetry(self) -> dict[str, Any]:
        return {
            "turns": self.turn_idx,
            "total_actions": sum(t.action_count for t in self.history),
            "parse_errors": sum(1 for t in self.history if t.parse_error),
            "exec_errors": sum(1 for t in self.history if not t.ok),
            "done_called": bool(self.robot.done_called),
            "success": any(t.success for t in self.history),
            "cumulative_reward": round(self._cumulative_reward, 6),
        }
