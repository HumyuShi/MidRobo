from __future__ import annotations

import os

os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")

import functools
import json
import logging
import shutil
import signal
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pear.sim.env import EpisodeLost, StatefulEnv
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import EnvResult, ServerContext

logger = logging.getLogger(__name__)


def _resolve_default_pyrua_rgb_root() -> str:
    env_override = os.environ.get("PYRUA_RGB_ROOT", "").strip()
    if env_override:
        return env_override
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "third_party" / "midrobo_rgb_runtime",
        here.parents[4] / "runtime",
    ]
    for cand in candidates:
        if (cand / "src" / "pyrualean").is_dir():
            return str(cand)
    return str(candidates[0])


DEFAULT_PYRUA_RGB_ROOT = _resolve_default_pyrua_rgb_root()

PYRUA_RAW_RGB_SYSTEM_PROMPT = (
    "[Thinking: on]\n"
    "On every turn, briefly reason inside <think>...</think> using the raw head & wrist RGB images, "
    "your grounded 3D anchors, robot state, and execution feedback, then emit concise Python code.\n"
    "[EmbodimentSpec]\n"
    "robot_id: franka_panda\n"
    'arms: ["R"]\n'
    "dof_per_arm: 7\n"
    "mobile_base: false\n"
    "max_reach_m: 0.850\n"
    "gripper_max_width_m: 0.080\n"
    "table_z_min_m: 0.765\n"
    "control_frame: world\n"
    'cameras_available: ["cam_head", "cam_right_wrist"]\n'
    "perception_mode: raw_pure_rgb_calibrated_anchor\n\n"
    "Control the single-arm Franka Panda ('R') using 100% RAW UNANNOTATED RGB cameras "
    "(NO depth sensor, NO 3D object detector, NO visual grid/ruler/crosshair overlays).\n"
    "World frame: x left(-x) to right(+x), y forward(+y), z up(+z), tabletop surface z = 0.765 m.\n"
    "NORMALIZED IMAGE COORDINATES ([0, 1000] on raw RGB images):\n"
    "- `u` runs 0 (left image edge) -> 1000 (right image edge); `v` runs 0 (top image edge) -> 1000 (bottom image edge).\n"
    "- Estimate object pixel coordinates `(u, v)` directly from the raw `[cam:head]` and `[cam:right_wrist]` images.\n"
    "CRITICAL ORIENTATION CONVENTION:\n"
    "- `rpy=(roll_deg, pitch_deg, yaw_deg)`: `pitch=90` points STRAIGHT DOWN (-z) for top-down grasps.\n"
    "- NEVER use `roll=180` or `pitch=180`! Use `rpy=(0.0, 90.0, obj['grasp_yaw_deg'])` (or omit `rpy` to keep down).\n\n"
    "Available persistent Raw-RGB Python API:\n"
    "- `obj = anchor(name, u, v, height=0.04, z=None, cam='cam_head', u2=None, v2=None)`:\n"
    "  Back-projects your 2D point `(u, v)` in [0, 1000] onto `z` (default `table_z + height/2`) via calibrated camera K, T\n"
    "  and saves `scene[name]` with `{'xyz', 'top_z', 'grasp_yaw_deg'}`. Pass `(u2, v2)` along an elongated object's ends\n"
    "  to auto-compute `grasp_yaw_deg`.\n"
    "- `obj = refine(name, u_wrist, v_wrist, cam='cam_right_wrist')`: triangulates exact 3D `(x, y, z)` from head + wrist rays\n"
    "  (essential for elevated targets like shelves, drawers, stove knobs, or tall containers).\n"
    "- `project(pt_or_name, cam='cam_head')` -> returns `{'u', 'v', 'in_bounds'}` in [0, 1000] for self-checking any 3D point.\n"
    "- `ray_to_plane(u, v, z=0.765, cam='cam_head')`.\n"
    "- `tgt = offset(obj, dx, dy, dz)` (relative shift in metres from an `anchor()` dict), `lerp(a, b, t)`, `bezier(a, v, b, t)`, `lerp_rpy(r1, r2, t)`.\n"
    "- `r = robot.move('R', tgt, rpy=(0.0, 90.0, yaw), mode='linear'|'plan')`, `robot.delta('R', (dx, dy, dz))`.\n"
    "- `g = robot.open('R')`, `g = robot.close('R')`, `robot.home('R')`, `robot.state()`, `descend_until_contact('R')`.\n\n"
    "MANDATORY RULE: `offset(None, ...)` is DISABLED and raises ValueError in Pure-RGB mode!\n"
    "ALWAYS call `obj = anchor(name, u, v, height=...)` FIRST using normalized [0, 1000] pixel coords "
    "(`height=0.02-0.04` for flat items like boxes/plates, `0.06-0.10` for bowls/mugs/cans), then use `offset(obj, dx, dy, dz)`.\n\n"
    "1-shot 2-turn example (pick mug and place on plate):\n"
    "Turn 1 (ground both targets from raw `[cam:head]`, approach & grasp):\n"
    "```python\n"
    "mug = anchor('mug', 435, 610, height=0.06)\n"
    "plate = anchor('plate', 690, 580, height=0.02)\n"
    "robot.open('R')\n"
    "r1 = robot.move('R', offset(mug, 0, 0, 0.12), rpy=(0.0, 90.0, mug['grasp_yaw_deg']), mode='plan')\n"
    "r2 = robot.move('R', offset(mug, 0, 0, 0.0), rpy=(0.0, 90.0, mug['grasp_yaw_deg']), mode='linear')\n"
    "g = robot.close('R')\n"
    "print(mug['xyz'], r1.ok, r2.ok, g.holding)\n"
    "```\n"
    "Turn 2 (after verifying `g.holding == True` and raw wrist image, lift, transport & release):\n"
    "```python\n"
    "robot.move('R', offset(mug, 0, 0, 0.16), rpy=(0.0, 90.0, mug['grasp_yaw_deg']), mode='linear')\n"
    "robot.move('R', offset(plate, 0, 0, 0.16), rpy=(0.0, 90.0, 0.0), mode='plan')\n"
    "robot.move('R', offset(plate, 0, 0, 0.05), rpy=(0.0, 90.0, 0.0), mode='linear')\n"
    "robot.open('R')\n"
    "robot.move('R', offset(plate, 0, 0, 0.16), rpy=(0.0, 90.0, 0.0), mode='linear')\n"
    "```\n\n"
    "Keep each turn SHORT (<= 15 lines of clean Python). Visually inspect raw head & wrist views after each move;\n"
    "if off by a few cm, re-anchor or use `refine()` / `robot.delta()`! Emit ONLY Python code after </think>.\n"
    "Emit `done()` ONLY after visually verifying the task is complete."
)


class _CellTimeout(TimeoutError):
    """Raised when a single policy Python cell exceeds CELL_TIMEOUT_S."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise _CellTimeout("python cell execution timed out")


class LiberoPyruaRawRgbEnv(StatefulEnv):
    """100% Raw-RGB Pure-RGB Calibrated Anchor-RUA (zero overlay, zero depth, zero GT) LIBERO environment on CPU Mesa EGL.

    Supports all 5 LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, `libero_90`):
      - Renders 100% raw unannotated RGB frames via `LiberoScene(..., rgb_only=True)` (zero grid/ruler/crosshair).
      - Preserves calibrated camera intrinsics/extrinsics `K, T` for `anchor()` / `refine()` / `project()`.
      - Exposes the MidRobo Unified Python API for cross-embodiment transfer.
    """

    MAX_STEP_N_BY_SUITE = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }
    TRIALS_PER_TASK = 50
    RENDER_THREAD_N = 2
    SINGLE_THREAD_VARIABLES = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    SLOT_RESOURCE = "libero"
    SERVER_RESOURCES = {"num_cpus": 1, "resources": {SLOT_RESOURCE: 1}}
    START_TIMEOUT_S = 600.0
    OPEN_TIMEOUT_S = 180.0
    STEP_TIMEOUT_S = 120.0
    CELL_TIMEOUT_S = 60
    MAX_TURNS = 18
    MAX_CONSECUTIVE_ERRS = 5

    SCHEMA: dict[str, tuple[str, ...]] = {}
    CAMERAS = ("cam:head", "cam:right_wrist")
    ENVIRONMENT_PROMPT = ""
    LOG_KEYS = ("turns", "solved", "sandbox_flagged")

    def __init__(self, suite: str, task_id: int, trial_id: int, max_turns: int | None = None) -> None:
        if suite not in self.MAX_STEP_N_BY_SUITE:
            raise ValueError(f"unknown suite {suite!r}; known: {sorted(self.MAX_STEP_N_BY_SUITE)}")
        assert 0 <= int(trial_id) < self.TRIALS_PER_TASK, f"trial {trial_id} out of range (0..{self.TRIALS_PER_TASK - 1})"

        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = int(trial_id)
        self.max_turns = int(max_turns or os.environ.get("PYRUA_MAX_TURNS") or self.MAX_TURNS)

        self.tmpdir: Path | None = None
        self.scene: Any = None
        self.toolkit: Any = None
        self.robo: Any = None
        self.arm: Any = None
        self.turns = 0
        self.consecutive_errs = 0
        self.prev_steps = 0

    @classmethod
    def server_n(cls, config: dict[str, Any], cluster_resources: dict[str, float]) -> int:
        slot_n = int(cluster_resources.get(cls.SLOT_RESOURCE, 0))
        if slot_n == 0:
            raise RuntimeError(
                f"no machine of the Ray cluster offers the resource {cls.SLOT_RESOURCE}: "
                "scripts/start_ray_node.sh gives a rollout machine LIBERO_SERVERS_PER_NODE of it"
            )
        return slot_n

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int | None:
        cap = config.get("session_cap")
        return int(cap) if cap is not None else None

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        mesa_dir = os.environ["LIBERO_MESA_DIR"]
        pyrua_root = str(context.config.get("pyrua_root") or os.environ.get("PYRUA_RGB_ROOT") or DEFAULT_PYRUA_RGB_ROOT)
        processes_per_server = int(context.config.get("processes_per_server", 3))
        max_turns = str(context.config.get("max_turns", cls.MAX_TURNS))

        variables = {
            **os.environ,
            **cls.SINGLE_THREAD_VARIABLES,
            "LD_LIBRARY_PATH": f"{mesa_dir}/lib"
            + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
            "__EGL_VENDOR_LIBRARY_FILENAMES": f"{mesa_dir}/share/glvnd/egl_vendor.d/50_mesa.json",
            "LIBGL_DRIVERS_PATH": f"{mesa_dir}/lib/dri",
            "GALLIUM_DRIVER": "llvmpipe",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "LP_NUM_THREADS": str(cls.RENDER_THREAD_N),
            "XDG_RUNTIME_DIR": os.path.join(os.environ.get("TMPDIR", "/tmp"), f"xdg_{os.environ.get('USER', 'root')}"),
            "PYRUALEAN_LIBERO_EGL_DEVICE": "0",
            "PYRUA_RGB_ROOT": pyrua_root,
            "PYRUA_RGB_ONLY": "1",
            "PYRUA_RAW_RGB": "1",
            "PYRUA_MAX_TURNS": max_turns,
            "CUDA_VISIBLE_DEVICES": "",
        }

        processes = [
            SimulatorProcess(
                f"sim-{idx}",
                cls,
                os.environ["LIBERO_PYTHON"],
                [pyrua_root, mesa_dir],
                variables,
                SimulatorProcess.PEAR_ROOT,
                context.log_dir,
            )
            for idx in range(processes_per_server)
        ]
        return processes, processes_per_server

    @classmethod
    @contextmanager
    def process_context(cls, context_args: list[str]) -> Iterator[None]:
        pyrua_root = context_args[0] if len(context_args) > 0 else os.environ.get("PYRUA_RGB_ROOT", DEFAULT_PYRUA_RGB_ROOT)
        mesa_dir = context_args[1] if len(context_args) > 1 else os.environ.get("LIBERO_MESA_DIR", "")

        os.environ["MUJOCO_GL"] = "egl"
        os.environ["EGL_PLATFORM"] = "device"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["PYRUA_RGB_ONLY"] = "1"
        os.environ["PYRUA_RAW_RGB"] = "1"
        os.environ.setdefault("PYRUALEAN_LIBERO_EGL_DEVICE", "0")
        os.makedirs(os.environ.setdefault("XDG_RUNTIME_DIR", f"/tmp/xdg_{os.getuid()}"), exist_ok=True)
        if mesa_dir:
            mesa_lib = os.path.join(mesa_dir, "lib")
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            if mesa_lib not in cur_ld.split(os.pathsep):
                os.environ["LD_LIBRARY_PATH"] = f"{mesa_lib}{os.pathsep}{cur_ld}" if cur_ld else mesa_lib
            os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", os.path.join(mesa_dir, "share/glvnd/egl_vendor.d/50_mesa.json"))
            os.environ.setdefault("LIBGL_DRIVERS_PATH", os.path.join(mesa_dir, "lib/dri"))
            os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
            os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
            os.environ.setdefault("LP_NUM_THREADS", str(cls.RENDER_THREAD_N))

        import torch

        orig_load = torch.load
        if not getattr(orig_load, "_pear_permissive", False):

            @functools.wraps(orig_load)
            def permissive_load(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("weights_only", False)
                return orig_load(*args, **kwargs)

            permissive_load._pear_permissive = True  # type: ignore[attr-defined]
            torch.load = permissive_load

        for entry in (os.path.join(pyrua_root, "src"), pyrua_root):
            if entry not in sys.path:
                sys.path.insert(0, entry)

        import pyrualean.hosts.libero_scene as ls

        if mesa_dir:
            vendor_file = os.path.join(mesa_dir, "share/glvnd/egl_vendor.d/50_mesa.json")
            if os.path.exists(vendor_file):
                ls._MESA_VENDOR = vendor_file

        import mujoco  # noqa: F401
        import robosuite  # noqa: F401
        import pyrualean.hosts.libero_dojo_tools  # noqa: F401
        import pyrualean.libero_xpl  # noqa: F401
        import pyrualean.midrobo_adapter  # noqa: F401
        import pyrualean.rgb_geo  # noqa: F401

        yield

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return f"{env_args['suite']}/task_{env_args['task_id']}"

    @classmethod
    def build_system_prompt(cls, _result: EnvResult) -> str:
        return PYRUA_RAW_RGB_SYSTEM_PROMPT

    def _cameras(self) -> dict[str, Any]:
        return {
            "cam_head": self.scene.camera_model("cam_head"),
            "cam_right_wrist": self.scene.camera_model("cam_right_wrist"),
        }

    def _render_images(self, _state: dict[str, Any]) -> list[Image.Image]:
        """Return 100% raw unannotated RGB PIL images (zero grid, zero ruler, zero crosshairs)."""
        out: list[Image.Image] = []
        for cam_name in ("cam_head", "cam_right_wrist"):
            rgb = np.ascontiguousarray(self.scene.view(cam_name)["color"], dtype=np.uint8)
            out.append(Image.fromarray(rgb, mode="RGB"))
        return out

    def open(self) -> EnvResult:
        from pyrualean.hosts.libero_dojo_tools import LiberoBackend, LiberoToolkit
        from pyrualean.hosts.libero_scene import CANONICAL_TABLE_Z, LiberoScene
        from pyrualean.libero_xpl import LiberoDojoRobot
        from pyrualean.midrobo_adapter import MidRoboArmToolkit

        self.tmpdir = Path(tempfile.mkdtemp(prefix="pear_pyrua_raw_rgb_ep_"))
        try:
            self.scene = LiberoScene(
                self.suite, self.task_id, self.trial_id, render="cpu", end_on_success=True, rgb_only=True
            )
            self.toolkit = LiberoToolkit(self.scene, None, self.tmpdir)
            backend = LiberoBackend(self.toolkit)
            self.robo = LiberoDojoRobot(backend)
            self.arm = MidRoboArmToolkit(
                self.robo,
                workspace=self.tmpdir / "workspace",
                max_turns=max(self.max_turns + 4, 24),
                episode_end="evaluator",
                scene_provider=None,
                gripper_max_width_m=0.080,
                rgb_only=True,
                camera_provider=self._cameras,
                table_z=CANONICAL_TABLE_Z,
            )
            state = self.arm.midrobo_robot.state()
            images = self._render_images(state)
            instruction = str(self.scene.task_language)
            self.prev_steps = int(self.scene.steps)
        except Exception as exc:
            self.close()
            raise EpisodeLost(f"LiberoPyruaRawRgbEnv open failed: {type(exc).__name__}: {exc}") from exc

        obs_text = (
            f"{instruction}\n"
            f"Initial state: {json.dumps(state, ensure_ascii=False, default=str)}\n"
            "Raw Pure-RGB mode (zero overlays): estimate target `(u, v)` in [0, 1000] directly from `[cam:head]` and call "
            "`anchor(name, u, v, height=...)` (plus optional `u2, v2` for elongated grasps, or `refine()` on raw wrist view)."
        )

        return {
            "images": images,
            "state": state,
            "actions": [],
            "rewards": [],
            "done": False,
            "executed": 0,
            "outcome": None,
            "instruction": instruction,
            "obs_text": obs_text,
            "turns": 0,
            "solved": False,
            "sandbox_flagged": False,
        }

    def step(self, action: dict[str, Any]) -> EnvResult:
        code = str(action.get("code", "")).strip()
        self.turns += 1
        self.arm._done_called = False

        if code.lower() in ("done", "done()"):
            res_obj: dict[str, Any] = {"stdout": "done() called", "done_called": True}
            done_called = True
        else:
            prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(self.CELL_TIMEOUT_S)
            try:
                res = self.arm.execute_tool("python", {"code": code})
                res_obj = res.result if isinstance(res.result, dict) else {"value": res.result}
            except _CellTimeout as exc:
                res_obj = {"exception": str(exc)}
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
            done_called = bool(getattr(self.arm, "_done_called", False))

        exc_str = str(res_obj.get("exception") or res_obj.get("error") or res_obj.get("traceback") or "")
        has_err = bool(exc_str.strip()) or (not code)
        self.consecutive_errs = self.consecutive_errs + 1 if has_err else 0

        cur_steps = int(self.scene.steps)
        delta_steps = max(0, cur_steps - self.prev_steps)
        self.prev_steps = cur_steps

        sandbox_flags = getattr(self.arm, "sandbox_flags", None)
        sandbox_flagged = bool(sandbox_flags)
        raw_solved = bool(self.scene.solved or self.scene.first_solved_step is not None)
        solved = raw_solved and (not sandbox_flagged)

        if solved:
            done = True
            outcome = "done"
        elif done_called:
            done = True
            outcome = "model_done"
        elif bool(self.scene.over()):
            done = True
            outcome = "budget"
        elif self.consecutive_errs >= self.MAX_CONSECUTIVE_ERRS:
            done = True
            outcome = "reject_cap"
        elif self.turns >= self.max_turns:
            done = True
            outcome = "turn_cap"
        else:
            done = False
            outcome = "error" if has_err else "ok"

        rewards = [1.0] if solved else [0.0]
        actions = [0] * delta_steps
        state = self.arm.midrobo_robot.state()

        if done:
            images = None
            obs_text = ""
        else:
            images = self._render_images(state)
            fb_obj = dict(res_obj)
            stdout_str = str(fb_obj.get("stdout") or "")
            if len(stdout_str) > 1600:
                fb_obj["stdout"] = "..." + stdout_str[-1500:]
            fb_obj["state"] = state
            if self.arm.midrobo_robot._anchor_store:
                fb_obj["anchors"] = {
                    k: {"xyz": v["xyz"], "yaw": v["grasp_yaw_deg"], "src": v["source"]}
                    for k, v in self.arm.midrobo_robot._anchor_store.items()
                }
            fb_obj["steps"] = cur_steps
            fb_obj["turn"] = self.turns
            fb_obj["max_turns"] = self.max_turns
            obs_text = json.dumps(fb_obj, ensure_ascii=False, default=str)[:3500]

        return {
            "images": images,
            "state": state,
            "actions": actions,
            "rewards": rewards,
            "done": done,
            "executed": delta_steps,
            "outcome": outcome,
            "instruction": str(self.scene.task_language),
            "obs_text": obs_text,
            "turns": self.turns,
            "solved": solved,
            "sandbox_flagged": sandbox_flagged,
        }

    def close(self) -> None:
        if self.toolkit is not None:
            try:
                self.toolkit.conclude()
            except Exception:
                pass
            self.toolkit = None
        if self.scene is not None:
            try:
                self.scene.close()
            except Exception:
                pass
            self.scene = None
        if self.tmpdir is not None:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            self.tmpdir = None
