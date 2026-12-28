"""Unified MidRobo Python API v4 prompt formatting, parsing, and safe execution."""

from __future__ import annotations

import ast
import base64
import contextlib
import copy
import io
import json
import math
import re
import signal
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from midrobo.primitives import bezier, lerp, lerp_rpy, offset, triangulate

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_ALLOWED_IMPORTS = frozenset({"math", "numpy", "json"})
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "input"})

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


class TurnTimeoutError(TimeoutError):
    pass


@dataclass(frozen=True)
class EmbodimentSpec:
    robot_id: str = "dual_arm_tabletop"
    arms: tuple[str, ...] = ("L", "R")
    dof_per_arm: int = 7
    mobile_base: bool = False
    arm_base_sep_m: float = 0.50
    max_reach_m: float = 0.75
    gripper_max_width_m: float = 0.08
    table_z_min_m: float = 0.72
    top_grasp_quat_wxyz: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    tcp_align_quat_wxyz: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    control_frame: str = "world"
    cameras_available: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
    perception_mode: str = "rgb_only"

    def format_block(self) -> str:
        lines = [
            "[EmbodimentSpec]",
            f"robot_id: {self.robot_id}",
            f"arms: {json.dumps(list(self.arms))}",
            f"dof_per_arm: {int(self.dof_per_arm)}",
            f"mobile_base: {json.dumps(bool(self.mobile_base))}",
            f"arm_base_sep_m: {round(float(self.arm_base_sep_m), 4)}",
            f"max_reach_m: {round(float(self.max_reach_m), 4)}",
            f"gripper_max_width_m: {round(float(self.gripper_max_width_m), 4)}",
            f"table_z_min_m: {round(float(self.table_z_min_m), 4)}",
            f"top_grasp_quat_wxyz: {json.dumps([round(float(v), 4) for v in self.top_grasp_quat_wxyz])}",
            f"tcp_align_quat_wxyz: {json.dumps([round(float(v), 4) for v in self.tcp_align_quat_wxyz])}",
            f"control_frame: {self.control_frame}",
            f"cameras_available: {json.dumps(list(self.cameras_available))}",
            f"perception_mode: {self.perception_mode}",
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class ParsedResponse:
    thinking: str
    code: str
    raw: str


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    stdout: str = ""
    last_expr: Any = None
    error: str | None = None
    error_type: str | None = None
    traceback: str | None = None


def build_system_prompt(
    *,
    thinking: bool = False,
    include_api_reference: bool = False,
) -> str:
    if thinking:
        base = (
            "Control the robot using Unified MidRobo Python API v4 with mixed granularity.\n"
            "Emit concise, syntax-valid Python statements (no `def window_*`, no `lambda`, no `try/except`).\n"
            "[Thinking: on]\n"
            "Before writing Python calls, reason concisely inside `<think>...</think>` about visual state "
            "and causal constraints; keep Python strictly outside `<think>`."
        )
    else:
        base = (
            "Control the robot using Unified MidRobo Python API v4 with mixed granularity.\n"
            "Emit concise, syntax-valid Python statements (no `def window_*`, no `lambda`, no `try/except`).\n"
            "[Thinking: off]\n"
            "Emit Python code directly without `<think>` blocks."
        )

    if not include_api_reference:
        return base

    return (
        base
        + "\n\nNative Primitives:\n"
        "- robot.move(arm, pos, rpy=None, mode='plan'|'linear')\n"
        "- robot.move_both(left_cmd, right_cmd)\n"
        "- robot.open(arm) / robot.close(arm) / done()\n"
        "- offset(ref, dx=0, dy=0, dz=0), lerp(p0, p1, t), lerp_rpy(r0, r1, t), bezier(start, via, end, t)\n"
        "Optional Extensions:\n"
        "- robot.delta(arm, dxyz, drpy=(0, 0, 0), mode='linear'), robot.stroke(...), robot.state(), "
        "anchor(...), descend_until_contact(...), triangulate(...)"
    )


def _format_arm_initial(
    arm_initial: Mapping[str, Any] | None,
    state: Mapping[str, Any] | None,
    default_frame: str = "world",
) -> dict[str, Any] | None:
    if arm_initial is not None:
        return {"arm_initial": dict(arm_initial)}
    if state is None:
        return None
    if "arm_initial" in state:
        return {"arm_initial": dict(state["arm_initial"])}
    arms = state.get("arms")
    if isinstance(arms, Mapping) and arms:
        formatted: dict[str, Any] = {}
        for arm_name, st in arms.items():
            if not isinstance(st, Mapping):
                continue
            entry: dict[str, Any] = {
                "frame": str(st.get("frame", default_frame)),
                "gripper": str(st.get("gripper", "open")),
            }
            if "xyz_m" in st:
                entry["xyz_m"] = list(st["xyz_m"])
            if "rpy_deg" in st:
                entry["rpy_deg"] = list(st["rpy_deg"])
            formatted[str(arm_name)] = entry
        if formatted:
            return {"arm_initial": formatted}
    return dict(state)


def build_user_message(
    task: str,
    *,
    embodiment: EmbodimentSpec | None = None,
    cameras: Sequence[str] = (),
    arm_initial: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    include_image_placeholders: bool = True,
) -> str:
    sections: list[str] = []
    if embodiment is not None:
        sections.append(embodiment.format_block())

    cam_prefix = ""
    if cameras:
        tag = "<image>" if include_image_placeholders else ""
        cam_prefix = "".join(f"[cam:{cam}]{tag}" for cam in cameras)

    task_line = f"{cam_prefix}\n{task.strip()}" if cam_prefix else task.strip()
    sections.append(task_line)

    default_frame = embodiment.control_frame if embodiment is not None else "world"
    init_payload = _format_arm_initial(arm_initial, state, default_frame=default_frame)
    if init_payload is not None:
        sections.append(json.dumps(init_payload, ensure_ascii=False, separators=(",", ":")))

    return "\n".join(sections)


def build_tool_message(
    *,
    arms_state: Mapping[str, Any] | None = None,
    ok: bool = True,
    cameras: Sequence[str] = (),
    error: str | None = None,
    stdout: str | None = None,
    extra: Mapping[str, Any] | None = None,
    include_image_placeholders: bool = True,
) -> dict[str, Any]:
    compact_arms: dict[str, Any] = {}
    if arms_state:
        raw_arms = arms_state.get("arms", arms_state) if isinstance(arms_state, Mapping) else {}
        if isinstance(raw_arms, Mapping):
            for arm_name, st in raw_arms.items():
                if not isinstance(st, Mapping):
                    continue
                entry: dict[str, Any] = {}
                if "gripper" in st:
                    entry["gripper"] = st["gripper"]
                if "holding" in st:
                    entry["holding"] = bool(st["holding"])
                if "xyz_m" in st:
                    entry["xyz_m"] = st["xyz_m"]
                if "rpy_deg" in st:
                    entry["rpy_deg"] = st["rpy_deg"]
                compact_arms[str(arm_name)] = entry

    payload: dict[str, Any] = {"ok": bool(ok), "arms": compact_arms}
    if error:
        payload["error"] = error
    if stdout:
        payload["stdout"] = stdout
    if extra:
        payload.update(extra)

    cam_prefix = ""
    if cameras:
        tag = "<image>" if include_image_placeholders else ""
        cam_prefix = "".join(f"[cam:{cam}]{tag}" for cam in cameras)

    json_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    text = f"{cam_prefix}\n{json_text}" if cam_prefix else json_text
    return {"role": "tool", "content": text}


def trim_image_history(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_images: int = 20,
) -> list[dict[str, Any]]:
    copied = [copy.deepcopy(dict(m)) for m in messages]
    if max_images < 0:
        return copied

    image_locs: list[tuple[int, int]] = []
    for mi, msg in enumerate(copied):
        content = msg.get("content")
        if isinstance(content, list):
            for ci, item in enumerate(content):
                if isinstance(item, Mapping) and item.get("type") in {"image_url", "image"}:
                    image_locs.append((mi, ci))

    drop_count = len(image_locs) - max_images
    if drop_count <= 0:
        return copied

    for mi, ci in image_locs[:drop_count]:
        copied[mi]["content"][ci] = {"type": "text", "text": "[earlier_image_omitted]"}
    return copied


def extract_code(text: str) -> ParsedResponse:
    raw = text or ""
    thinking = "\n".join(m.strip() for m in _THINK_RE.findall(raw) if m.strip())
    body = _THINK_RE.sub("", raw)
    if "<think>" in body.lower() and "</think>" not in body.lower():
        idx = body.lower().find("<think>")
        if not thinking:
            thinking = body[idx + len("<think>") :].strip()
        body = body[:idx]

    fences = _CODE_FENCE_RE.findall(body)
    code = "\n\n".join(b.strip() for b in fences if b.strip()) if fences else body.strip()
    return ParsedResponse(thinking=thinking, code=code, raw=raw)


def encode_image_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    ext = path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext or "png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def _safe_import(name: str, *_args: Any, **_kwargs: Any) -> Any:
    allowed = {"math": math, "numpy": np, "json": json}
    if name in allowed:
        return allowed[name]
    raise ImportError(f"Import '{name}' is not allowed in MidRobo execution namespace")


def build_namespace(robot: Any) -> dict[str, Any]:
    builtins_map = dict(_SAFE_BUILTINS)
    builtins_map["__import__"] = _safe_import
    return {
        "__builtins__": builtins_map,
        "math": math,
        "np": np,
        "robot": robot,
        "offset": offset,
        "lerp": lerp,
        "lerp_rpy": lerp_rpy,
        "bezier": bezier,
        "triangulate": triangulate,
        "anchor": robot.anchor,
        "descend_until_contact": robot.descend_until_contact,
        "done": robot.done,
    }


def validate_code(code: str) -> ast.Module:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in _ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed import from: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                raise ValueError(f"Disallowed builtin call: {node.func.id}()")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder access: .{node.attr}")
    return tree


@contextlib.contextmanager
def _alarm_timeout(timeout_s: float | None):
    if (
        timeout_s is None
        or timeout_s <= 0
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    def _handler(_signum: int, _frame: Any) -> None:
        raise TurnTimeoutError(f"Turn execution exceeded timeout ({timeout_s:.2f}s)")

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def exec_code(
    code: str,
    namespace: dict[str, Any],
    *,
    timeout_s: float | None = None,
) -> None:
    tree = validate_code(code)
    with _alarm_timeout(timeout_s):
        exec(compile(tree, filename="<midrobo>", mode="exec"), namespace, namespace)


def exec_code_captured(
    code: str,
    namespace: dict[str, Any],
    *,
    timeout_s: float | None = 10.0,
) -> ExecutionResult:
    stdout_buf = io.StringIO()
    last_expr: Any = None
    try:
        tree = validate_code(code)
        body = list(tree.body)
        tail_expr: ast.Expression | None = None
        if body and isinstance(body[-1], ast.Expr):
            tail_expr = ast.Expression(body=body.pop().value)
            ast.fix_missing_locations(tail_expr)

        mod = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(mod)

        with contextlib.redirect_stdout(stdout_buf), _alarm_timeout(timeout_s):
            if mod.body:
                exec(compile(mod, filename="<midrobo>", mode="exec"), namespace, namespace)
            if tail_expr is not None:
                last_expr = eval(
                    compile(tail_expr, filename="<midrobo>", mode="eval"),
                    namespace,
                    namespace,
                )

        return ExecutionResult(
            ok=True,
            stdout=stdout_buf.getvalue(),
            last_expr=last_expr,
        )
    except Exception as exc:
        return ExecutionResult(
            ok=False,
            stdout=stdout_buf.getvalue(),
            last_expr=None,
            error=f"{type(exc).__name__}: {exc}",
            error_type=type(exc).__name__,
            traceback=traceback.format_exc(limit=4),
        )
