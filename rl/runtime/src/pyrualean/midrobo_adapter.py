"""MidRobo Unified Python API v4 adapter over PyRUA-Lean's 3-bench execution engine.

Preserves 100% of PyRUA-Lean's kinematics, IK reachability diagnostics, depth back-projection,
and grounded object localization across RoboTwin 2.0, LIBERO, and RoboDojo, while aligning the
model-facing Python API and emitted trajectories to MidRobo's training style:
  - `scene = perceive_scene()`
  - `offset(ref, dx, dy, dz)`, `lerp(a, b, t)`, `bezier(a, v, b, t)`, `lerp_rpy(r1, r2, t)`
  - `robot.move(arm, pt, rpy=(r, p, y), mode='linear'|'plan')`
  - `robot.move_both((pt_l, rpy_l, mode_l), (pt_r, rpy_r, mode_r))`
  - `robot.open(arm)`, `robot.close(arm)`, `robot.width(arm, w)`, `robot.home(arm)`
  - `robot.state()`, `robot.locate(query, cam)`, `robot.back_project(r, c, cam)`, `robot.show(cam)`
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .arms import ArmToolkit
from .rgb_geo import (
    CameraModel,
    compute_grasp_yaw_deg,
    epipolar_polyline,
    make_anchor_dict,
    triangulate_observations,
)
from .robodojo import RobodojoRobot


def _norm_arm(arm: str, allowed: tuple[str, ...]) -> tuple[str, str]:
    """Return (short_code 'L'|'R', pyrua_arm 'left'|'right')."""
    s = str(arm).strip().lower()
    if s in ("l", "left"):
        short, full = "L", "left"
    elif s in ("r", "right"):
        short, full = "R", "right"
    else:
        raise ValueError(f"arm must be 'L'/'R' (or 'left'/'right'), got {arm!r}")
    if full not in allowed:
        avail = ["L" if a == "left" else "R" for a in allowed]
        raise ValueError(f"arm {arm!r} not available on this robot (available: {avail})")
    return short, full


def _extract_xyz(ref: Any) -> tuple[float, float, float]:
    if ref is None:
        return (0.0, 0.0, 0.0)
    if isinstance(ref, dict):
        if "xyz" in ref:
            v = ref["xyz"]
            return (float(v[0]), float(v[1]), float(v[2]))
        if "center_xyz" in ref and ref["center_xyz"] is not None:
            v = ref["center_xyz"]
            return (float(v[0]), float(v[1]), float(v[2]))
        if "xyz_m" in ref:
            v = ref["xyz_m"]
            return (float(v[0]), float(v[1]), float(v[2]))
        if "pose" in ref:
            v = ref["pose"]
            return (float(v[0]), float(v[1]), float(v[2]))
    if hasattr(ref, "center_xyz") and getattr(ref, "center_xyz") is not None:
        v = getattr(ref, "center_xyz")
        return (float(v[0]), float(v[1]), float(v[2]))
    if hasattr(ref, "xyz") and getattr(ref, "xyz") is not None:
        v = getattr(ref, "xyz")
        return (float(v[0]), float(v[1]), float(v[2]))
    if isinstance(ref, (list, tuple)) and len(ref) >= 3:
        return (float(ref[0]), float(ref[1]), float(ref[2]))
    raise ValueError(f"Cannot extract 3D xyz from ref={ref!r}")


def offset(
    ref: Any,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    **kwargs: Any,
) -> tuple[float, float, float]:
    """Return 3-decimal (x+dx, y+dy, z+dz) from a scene object dict, xyz tuple, or None."""
    if kwargs or (ref is None and (abs(float(dx)) > 5.0 or abs(float(dy)) > 5.0)):
        bad_kw = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
        raise ValueError(
            "offset() only shifts 3D world coordinates in metres (e.g. offset(obj, 0, 0, 0.12)). "
            "To ground [0, 1000] image coordinates into 3D, call anchor(name, u, v, height=...) instead! "
            f"Got ref={ref!r}, dx={dx!r}, dy={dy!r}, dz={dz!r}" + (f", kwargs=({bad_kw})" if bad_kw else "")
        )
    x, y, z = _extract_xyz(ref)
    return (round(x + float(dx), 4), round(y + float(dy), 4), round(z + float(dz), 4))


def lerp(a: Sequence[float], b: Sequence[float], t: float) -> tuple[float, float, float]:
    """Linear interpolation between 3D points a and b at t in [0, 1]."""
    u = float(t)
    return (
        round((1.0 - u) * float(a[0]) + u * float(b[0]), 4),
        round((1.0 - u) * float(a[1]) + u * float(b[1]), 4),
        round((1.0 - u) * float(a[2]) + u * float(b[2]), 4),
    )


def bezier(a: Sequence[float], via: Sequence[float], b: Sequence[float], t: float) -> tuple[float, float, float]:
    """Quadratic Bezier curve from a through control point via to b at t in [0, 1]."""
    u = float(t)
    om = 1.0 - u
    return (
        round(om * om * float(a[0]) + 2 * om * u * float(via[0]) + u * u * float(b[0]), 4),
        round(om * om * float(a[1]) + 2 * om * u * float(via[1]) + u * u * float(b[1]), 4),
        round(om * om * float(a[2]) + 2 * om * u * float(via[2]) + u * u * float(b[2]), 4),
    )


def _lerp_deg(a: float, b: float, t: float) -> float:
    diff = ((float(b) - float(a) + 180.0) % 360.0) - 180.0
    return round(float(a) + float(t) * diff, 2)


def lerp_rpy(r1: Sequence[float], r2: Sequence[float], t: float) -> tuple[float, float, float]:
    """Shortest-arc linear interpolation between two (roll, pitch, yaw) degree tuples."""
    return (
        _lerp_deg(r1[0], r2[0], t),
        _lerp_deg(r1[1], r2[1], t),
        _lerp_deg(r1[2], r2[2], t),
    )


@dataclass(frozen=True)
class MoveResult:
    arm: str
    ok: bool
    final_xyz: tuple[float, float, float]
    rpy_deg: tuple[float, float, float]
    dist_m: float
    orient_err_deg: float
    blocked: bool
    err: str | None
    hint: str | None
    steps: int
    truncated: bool

    @property
    def message(self) -> str:
        """Legacy alias for err / hint used by MidRobo mid-trained trajectories."""
        parts = [p for p in (self.err, self.hint) if p]
        return "; ".join(str(p) for p in parts) if parts else ("ok" if self.ok else "failed")

    @property
    def error(self) -> str | None:
        """Legacy alias for err."""
        return self.err


@dataclass(frozen=True)
class DualMoveResult:
    ok: bool
    left: MoveResult
    right: MoveResult
    err: str | None
    hint: str | None

    def __iter__(self):
        yield self.left
        yield self.right


@dataclass(frozen=True)
class GripperResult:
    arm: str
    ok: bool
    commanded: str
    opening: float
    holding: bool
    width_m: float | None
    truncated: bool


@dataclass(frozen=True)
class HomeResult:
    arm: str
    ok: bool
    max_joint_err_rad: float
    steps: int
    truncated: bool


@dataclass(frozen=True)
class LocatedObject:
    found: bool
    query: str
    xyz: tuple[float, float, float] | None
    top_z: float | None
    lwh_m: tuple[float, float, float] | None
    grasp_yaw_deg: float | None
    score: float | None
    camera: str


class SceneProxyDict(dict):
    """Smart scene dict that auto-populates lazily via `scene_provider` and supports fuzzy key fallback."""

    def __init__(self, provider: Callable[[], dict[str, dict[str, Any]]] | None, initial: dict[str, Any] | None = None):
        super().__init__(initial or {})
        self._provider = provider
        self._populated = bool(initial)

    def _ensure(self) -> None:
        if not self._populated and self._provider is not None:
            sc = self._provider() or {}
            super().clear()
            super().update(sc)
            self._populated = True

    def refresh(self) -> "SceneProxyDict":
        if self._provider is not None:
            sc = self._provider() or {}
            super().clear()
            super().update(sc)
            self._populated = True
        return self

    def _resolve_key(self, key: Any) -> Any:
        self._ensure()
        if super().__contains__(key):
            return key
        if not isinstance(key, str):
            return None
        kl = key.strip().lower()
        keys = list(super().keys())
        # 1. Exact case-insensitive
        for k in keys:
            if k.lower() == kl:
                return k
        # 2. Strip common MuJoCo/LIBERO suffixes (_1_main, _main)
        def _stem(s: str) -> str:
            s = s.lower().strip()
            for suf in ("_1_main", "_2_main", "_main"):
                if s.endswith(suf):
                    s = s[: -len(suf)]
            return s.replace("_", "").replace("-", "").replace(" ", "")
        ks = _stem(key)
        stem_hits = [k for k in keys if _stem(k) == ks]
        if len(stem_hits) == 1:
            return stem_hits[0]
        # 3. Substring match (prefer unique hit)
        sub_hits = [k for k in keys if kl in k.lower() or k.lower() in kl]
        if len(sub_hits) == 1:
            return sub_hits[0]
        # 4. Prefix alpha match for 0-vs-1 indexing (e.g. button0 -> button1 if button0 absent)
        import re as _re
        m = _re.match(r"^([a-zA-Z_]+)(\d+)$", kl)
        if m:
            pref, idx = m.group(1).rstrip("_"), int(m.group(2))
            for cand_idx in (idx + 1, idx - 1):
                for sep in ("", "_"):
                    cand = f"{pref}{sep}{cand_idx}"
                    for k in keys:
                        if k.lower() == cand:
                            return k
            pref_hits = [k for k in keys if k.lower().startswith(pref)]
            if pref_hits:
                return pref_hits[0]
        return None

    def __getitem__(self, key: Any) -> Any:
        rk = self._resolve_key(key)
        if rk is not None:
            return super().__getitem__(rk)
        raise KeyError(f"Object {key!r} not in scene; exact available keys: {list(super().keys())}")

    def get(self, key: Any, default: Any = None) -> Any:
        rk = self._resolve_key(key)
        return super().__getitem__(rk) if rk is not None else default

    def __contains__(self, key: Any) -> bool:
        return self._resolve_key(key) is not None

    def keys(self):
        self._ensure()
        return super().keys()

    def items(self):
        self._ensure()
        return super().items()

    def values(self):
        self._ensure()
        return super().values()

    def __iter__(self):
        self._ensure()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure()
        return super().__len__()

    def __repr__(self) -> str:
        self._ensure()
        return super().__repr__()

    def __call__(self) -> "SceneProxyDict":
        return self.refresh()


def _parse_arm_cmd(cmd: Sequence[Any]) -> tuple[tuple[float, float, float], tuple[float, float, float] | None, str]:
    if len(cmd) == 2:
        pt, rpy = cmd
        mode = "linear"
    elif len(cmd) == 3:
        pt, rpy, mode = cmd
    else:
        raise ValueError(f"move_both arm tuple must be (pt, rpy) or (pt, rpy, mode), got len={len(cmd)}")
    pt3 = _extract_xyz(pt)
    rpy3 = None if rpy is None else (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    return pt3, rpy3, str(mode)


class MidRoboRobot:
    """MidRobo Unified Python API v4 facade over any PyRUA-Lean RobodojoRobot subclass."""

    def __init__(
        self,
        robo: RobodojoRobot,
        *,
        scene_provider: Callable[[], dict[str, dict[str, Any]]] | None = None,
        dual_move_fn: Callable[..., DualMoveResult] | None = None,
        gripper_max_width_m: float = 0.09,
        rgb_only: bool = True,
        camera_provider: Callable[[], dict[str, CameraModel]] | None = None,
        table_z: float = 0.765,
        contact_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self._robo = robo
        self._rgb_only = bool(rgb_only)
        self._camera_provider = camera_provider
        self._table_z = float(table_z)
        self._contact_fn = contact_fn
        # Policy-constructed geometric anchors (populated ONLY by model's own 2D pointing calls in rgb_only)
        self._anchor_store: dict[str, dict[str, Any]] = {}
        self._anchor_obs: dict[str, list[tuple[CameraModel, float, float]]] = {}
        self._epipolar_guides: dict[str, dict[str, tuple[CameraModel, float, float, float, float, int]]] = {}
        if self._rgb_only:
            self._scene_provider = lambda: self._anchor_store
        else:
            self._scene_provider = scene_provider
        self._dual_move_fn = dual_move_fn
        self._gripper_max_width_m = float(gripper_max_width_m)
        self._allowed_arms: tuple[str, ...] = tuple(getattr(robo, "ARMS", ("left", "right")))
        self.ARMS: tuple[str, ...] = tuple("L" if a == "left" else "R" for a in self._allowed_arms)
        self.CAMERAS: tuple[str, ...] = tuple(getattr(robo, "CAMERAS", ("cam_head",)))

    def _to_move_res(self, short: str, m: Any) -> MoveResult:
        return MoveResult(
            arm=short,
            ok=bool(m.reached),
            final_xyz=tuple(round(float(v), 4) for v in m.final_xyz),
            rpy_deg=(round(float(m.roll), 2), round(float(m.pitch), 2), round(float(m.yaw), 2)),
            dist_m=round(float(m.dist_to_target_m), 4),
            orient_err_deg=round(float(m.orientation_error_deg), 2),
            blocked=bool(m.blocked),
            err=m.ik_error,
            hint=m.note,
            steps=int(m.steps_used),
            truncated=bool(m.truncated),
        )

    def move(
        self,
        arm: str,
        target: Any,
        *pos_args: Any,
        rpy: Sequence[float] | None = None,
        mode: str = "linear",
        speed: float | None = None,
        **_extra_kwargs: Any,
    ) -> MoveResult:
        """Move arm ('L' or 'R') grasp point to target=(x, y, z) in world frame.

        Supports both v4 form `move(arm, pt, rpy=(r,p,y), mode='linear')` and MidRobo R6 positional
        form `move(arm, obj_name, (dx,dy,dz), (r,p,y), 'linear')` or `move(arm, pt, (r,p,y), 'linear')`.
        rpy=(roll_deg, pitch_deg, yaw_deg): pitch=0 horizontal forward, pitch=90 straight down,
        yaw=0 forward (+y) / +90 left (-x), roll=0 fingers side-by-side. Omit rpy to keep current
        orientation. mode='linear' (straight Cartesian line), 'plan' (joint-space swing), or 'auto'.
        Current gripper state is preserved automatically.
        """
        short, full = _norm_arm(arm, self._allowed_arms)
        # Support MidRobo R6 positional form: move(arm, obj_name, offset_xyz, rpy, mode)
        if isinstance(target, str):
            sc = self._scene_provider() if self._scene_provider is not None else {}
            if target not in sc:
                # Fuzzy fallback match by substring
                cands = [k for k in sc if target.lower() in k.lower() or k.lower() in target.lower()]
                if cands:
                    target = sc[cands[0]]
                else:
                    raise KeyError(f"Object {target!r} not in scene (available: {list(sc.keys())})")
            else:
                target = sc[target]
            if pos_args:
                off = pos_args[0]
                # Only treat a 3-tuple as a metre offset if all entries are small (<= 2.5m);
                # larger numbers (e.g. (-179.9, 0.1, -176.9)) are rpy degrees!
                if (
                    isinstance(off, (list, tuple))
                    and len(off) == 3
                    and all(isinstance(v, (int, float)) for v in off)
                    and max(abs(float(v)) for v in off) <= 2.5
                ):
                    bx, by, bz = _extract_xyz(target)
                    target = (bx + float(off[0]), by + float(off[1]), bz + float(off[2]))
                    pos_args = pos_args[1:]
        if pos_args:
            if rpy is None and isinstance(pos_args[0], (list, tuple)) and len(pos_args[0]) == 3:
                rpy = pos_args[0]
                pos_args = pos_args[1:]
            if pos_args and isinstance(pos_args[0], str):
                mode = pos_args[0]
        pt = _extract_xyz(target)
        r_deg = p_deg = y_deg = None
        if rpy is not None:
            r_deg, p_deg, y_deg = float(rpy[0]), float(rpy[1]), float(rpy[2])
            # Bridge MidRobo R6 XYZ-Euler top-down convention (|roll|~180 or |pitch|~180)
            # cleanly into PyRUA-Lean's native (roll=0, pitch=90 straight-down, yaw) frame.
            if (abs(r_deg) > 135.0 and abs(p_deg) < 40.0) or abs(p_deg) > 135.0:
                tilt = abs(p_deg) if abs(r_deg) > 135.0 else abs(180.0 - abs(p_deg))
                r_deg = 0.0
                p_deg = max(55.0, min(90.0, 90.0 - tilt))
                y_deg = ((y_deg + 180.0) % 360.0) - 180.0
        mode_map = {"linear": "line", "line": "line", "cartesian": "line", "plan": "joint", "joint": "joint", "auto": "auto"}
        path_str = mode_map.get(str(mode).strip().lower(), "auto")
        m = self._robo.move_to(
            xyz=pt,
            arm=full,
            gripper=0,
            pitch=p_deg,
            yaw=y_deg,
            roll=r_deg,
            path=path_str,
        )
        # Auto-fallback from 'line' to 'auto' ONLY when PyRUA-Lean explicitly reports the target
        # itself is reachable via path='auto' (straight line singularity / reach boundary).
        if not m.reached and path_str == "line" and m.ik_error and "path='auto'" in str(m.ik_error):
            m = self._robo.move_to(
                xyz=pt,
                arm=full,
                gripper=0,
                pitch=p_deg,
                yaw=y_deg,
                roll=r_deg,
                path="auto",
            )
        # Auto micro-lift (+0.03m) ONLY when PyRUA-Lean explicitly rejects for arm-table collision
        if not m.reached and m.ik_error and "into the table" in str(m.ik_error):
            lifted = (pt[0], pt[1], pt[2] + 0.03)
            m2 = self._robo.move_to(
                xyz=lifted,
                arm=full,
                gripper=0,
                pitch=p_deg,
                yaw=y_deg,
                roll=r_deg,
                path="auto",
            )
            if m2.reached or (m2.dist_to_target_m < m.dist_to_target_m):
                m = m2
                print(f"[move:{short}] auto-lifted +0.03m to clear tabletop -> final={tuple(round(float(v), 4) for v in m.final_xyz)}")
        res = self._to_move_res(short, m)
        if not res.ok or res.blocked:
            print(
                f"[move:{short}] ok={res.ok} target={tuple(round(v, 3) for v in pt)} "
                f"final={res.final_xyz} dist={res.dist_m}m orient_err={res.orient_err_deg}deg "
                f"blocked={res.blocked} err={res.err} hint={res.hint}"
            )
        return res

    def move_both(
        self,
        left: Sequence[Any],
        right: Sequence[Any],
    ) -> DualMoveResult:
        """Synchronized dual-arm motion: move_both((pt_l, rpy_l, mode_l), (pt_r, rpy_r, mode_r))."""
        if "left" not in self._allowed_arms or "right" not in self._allowed_arms:
            raise ValueError("move_both requires a dual-arm robot")
        def _resolve_arm_tuple(cmd: Sequence[Any]):
            c = list(cmd)
            if c and isinstance(c[0], str):
                sc = self._scene_provider() if self._scene_provider is not None else {}
                proxy = SceneProxyDict(self._scene_provider, sc)
                obj = proxy[c[0]]
                c = [obj, *c[1:]]
                if (
                    len(c) >= 2
                    and isinstance(c[1], (list, tuple))
                    and len(c[1]) == 3
                    and all(isinstance(v, (int, float)) for v in c[1])
                    and max(abs(float(v)) for v in c[1]) <= 2.5
                ):
                    bx, by, bz = _extract_xyz(c[0])
                    c = [(bx + float(c[1][0]), by + float(c[1][1]), bz + float(c[1][2])), *c[2:]]
            return _parse_arm_cmd(c)

        pt_l, rpy_l, mode_l = _resolve_arm_tuple(left)
        pt_r, rpy_r, mode_r = _resolve_arm_tuple(right)

        if self._dual_move_fn is not None:
            return self._dual_move_fn(pt_l, rpy_l, mode_l, pt_r, rpy_r, mode_r)

        # Synchronized micro-step interpolation fallback (keeps both arms level during lifts)
        st = self._robo.state()
        cur_l = tuple(float(v) for v in st.left.tcp_pos)
        cur_r = tuple(float(v) for v in st.right.tcp_pos)
        cur_rpy_l = (float(st.left.roll), float(st.left.pitch), float(st.left.yaw))
        cur_rpy_r = (float(st.right.roll), float(st.right.pitch), float(st.right.yaw))
        tgt_rpy_l = cur_rpy_l if rpy_l is None else rpy_l
        tgt_rpy_r = cur_rpy_r if rpy_r is None else rpy_r

        dist_l = math.dist(cur_l, pt_l)
        dist_r = math.dist(cur_r, pt_r)
        max_d = max(dist_l, dist_r)
        n_sub = max(1, min(10, int(math.ceil(max_d / 0.025)))) if max_d > 0.03 else 1

        res_l: MoveResult | None = None
        res_r: MoveResult | None = None
        for k in range(1, n_sub + 1):
            t = k / n_sub
            wp_l = lerp(cur_l, pt_l, t)
            wp_r = lerp(cur_r, pt_r, t)
            wr_l = lerp_rpy(cur_rpy_l, tgt_rpy_l, t) if rpy_l is not None else None
            wr_r = lerp_rpy(cur_rpy_r, tgt_rpy_r, t) if rpy_r is not None else None
            res_l = self.move("L", wp_l, rpy=wr_l, mode=mode_l if n_sub == 1 else "linear")
            res_r = self.move("R", wp_r, rpy=wr_r, mode=mode_r if n_sub == 1 else "linear")
            if res_l.truncated or res_r.truncated:
                break
            if (not res_l.ok and res_l.err) or (not res_r.ok and res_r.err):
                break

        assert res_l is not None and res_r is not None
        ok = bool(res_l.ok and res_r.ok)
        errs = [e for e in (res_l.err, res_r.err) if e]
        hints = [h for h in (res_l.hint, res_r.hint) if h]
        return DualMoveResult(
            ok=ok,
            left=res_l,
            right=res_r,
            err="; ".join(errs) if errs else None,
            hint="; ".join(hints) if hints else None,
        )

    dual = move_both

    def delta(
        self,
        arm: str,
        dxyz: Sequence[float],
        drpy: Sequence[float] | None = None,
        mode: str = "linear",
    ) -> MoveResult:
        """Relative Cartesian motion by (dx, dy, dz) from current TCP position."""
        short, full = _norm_arm(arm, self._allowed_arms)
        st = self._robo.state()
        a = getattr(st, full)
        cur = tuple(float(v) for v in a.tcp_pos)
        tgt = (cur[0] + float(dxyz[0]), cur[1] + float(dxyz[1]), cur[2] + float(dxyz[2]))
        rpy = None
        if drpy is not None:
            rpy = (float(a.roll) + float(drpy[0]), float(a.pitch) + float(drpy[1]), float(a.yaw) + float(drpy[2]))
        return self.move(short, tgt, rpy=rpy, mode=mode)

    def open(self, arm: str) -> GripperResult:
        """Fully open the gripper of arm ('L' or 'R')."""
        short, full = _norm_arm(arm, self._allowed_arms)
        g = self._robo.set_gripper(full, -1)
        return GripperResult(
            arm=short,
            ok=True,
            commanded="open",
            opening=round(float(g.opening), 3),
            holding=bool(g.holding),
            width_m=None if g.width_m is None else round(float(g.width_m), 4),
            truncated=bool(g.truncated),
        )

    def close(self, arm: str) -> GripperResult:
        """Close the gripper of arm ('L' or 'R') and report holding/width_m."""
        short, full = _norm_arm(arm, self._allowed_arms)
        g = self._robo.set_gripper(full, 1)
        res = GripperResult(
            arm=short,
            ok=True,
            commanded="closed",
            opening=round(float(g.opening), 3),
            holding=bool(g.holding),
            width_m=None if g.width_m is None else round(float(g.width_m), 4),
            truncated=bool(g.truncated),
        )
        if not res.holding:
            try:
                a = getattr(self._robo.state(), full)
                tcp = tuple(round(float(v), 4) for v in a.tcp_pos)
            except Exception:
                tcp = None
            print(f"[close:{short}] holding=False opening={res.opening} width_m={res.width_m} tcp={tcp}")
        return res

    def width(self, arm: str, width_m: float) -> GripperResult:
        """Set gripper opening width in metres (0.0=closed .. gripper_max_width_m=open)."""
        short, full = _norm_arm(arm, self._allowed_arms)
        opening = max(0.0, min(1.0, float(width_m) / max(1e-6, self._gripper_max_width_m)))
        # SIM-BUG-1 fix: `robo.set_gripper` only permits `opening in (0, 1]` with `robo.OPEN (-1)`.
        # Passing `cmd=1 (CLOSE)` with `opening` raises ValueError; use CLOSE(1) without opening when 0.
        if opening <= 0.0:
            g = self._robo.set_gripper(full, 1)
        else:
            g = self._robo.set_gripper(full, -1, opening=opening)
        return GripperResult(
            arm=short,
            ok=True,
            commanded=f"width({width_m:.3f}m)",
            opening=round(float(g.opening), 3),
            holding=bool(g.holding),
            width_m=None if g.width_m is None else round(float(g.width_m), 4),
            truncated=bool(g.truncated),
        )

    def home(self, arm: str = "both") -> HomeResult:
        """Return arm ('L', 'R', or 'both') to its starting joint posture."""
        s = str(arm).strip().lower()
        if s == "both":
            short, full = "both", "both"
        else:
            short, full = _norm_arm(arm, self._allowed_arms)
        h = self._robo.home(full)
        return HomeResult(
            arm=short,
            ok=bool(h.reached),
            max_joint_err_rad=round(float(h.max_joint_error_rad), 4),
            steps=int(h.steps_used),
            truncated=bool(h.truncated),
        )

    def state(self, arm: str | None = None) -> dict[str, Any]:
        """Return current arm states: {'L': {'xyz_m', 'rpy_deg', 'opening'}, 'R': ...}, or a single arm dict if `arm` is given."""
        st = self._robo.state()
        out: dict[str, Any] = {"step": int(st.step), "truncated": bool(st.truncated)}
        for full, short in (("left", "L"), ("right", "R")):
            if full not in self._allowed_arms:
                continue
            a = getattr(st, full, None)
            if a is None:
                continue
            out[short] = {
                "xyz_m": tuple(round(float(v), 4) for v in a.tcp_pos),
                "rpy_deg": (round(float(a.roll), 2), round(float(a.pitch), 2), round(float(a.yaw), 2)),
                "opening": round(float(a.gripper), 3),
            }
        if arm is not None:
            short, _ = _norm_arm(arm, self._allowed_arms)
            return dict(out[short])
        return out

    def camera(self, cam: str = "cam_head") -> dict[str, Any]:
        """Return calibrated pure-RGB camera metadata (images are already attached every turn)."""
        if self._camera_provider is not None:
            cm = self._resolve_camera(cam, prefer_wrist=("wrist" in str(cam).lower()))
            return {
                "name": cm.name,
                "width": cm.width,
                "height": cm.height,
                "table_z": self._table_z,
                "note": "RGB images with [0, 1000] rulers are already shown every turn; call anchor(name, u, v, height=...) to ground 3D.",
            }
        return {"name": str(cam), "table_z": self._table_z}

    def locate(self, query: str, cam: str = "cam_head") -> LocatedObject:
        """Locate an object by natural-language description using grounded mask + depth."""
        if self._rgb_only:
            raise RuntimeError("robot.locate() is disabled in rgb_only mode (no depth / no 3D object perception).")
        res = self._robo.locate(str(query), str(cam))
        lwh = None
        if res.length_m is not None and res.width_m is not None and res.height_m is not None:
            lwh = (round(float(res.length_m), 4), round(float(res.width_m), 4), round(float(res.height_m), 4))
        return LocatedObject(
            found=bool(res.found),
            query=str(query),
            xyz=None if res.center_xyz is None else tuple(round(float(v), 4) for v in res.center_xyz),
            top_z=None if res.top_z is None else round(float(res.top_z), 4),
            lwh_m=lwh,
            grasp_yaw_deg=None if res.grasp_yaw is None else round(float(res.grasp_yaw), 1),
            score=None if res.score is None else round(float(res.score), 3),
            camera=str(cam),
        )

    def back_project(self, row: int, col: int, cam: str = "cam_head") -> dict[str, Any]:
        """Back-project pixel (row, col) on camera image to world 3D surface point."""
        if self._rgb_only:
            raise RuntimeError("robot.back_project() is disabled in rgb_only mode (no depth camera).")
        wp = self._robo.back_project(int(row), int(col), str(cam))
        return {
            "pixel": (int(wp.pixel[0]), int(wp.pixel[1])),
            "xyz": tuple(round(float(v), 4) for v in wp.xyz),
            "depth_m": round(float(wp.depth_m), 4),
            "camera": str(wp.camera),
        }

    def show(self, cam: str = "cam_head") -> None:
        """Attach the latest RGB image of `cam` to this turn's observation feedback."""
        self._robo.show(str(cam))

    # -- Pure-RGB Calibrated Anchor-RUA pure-RGB geometry & tactile methods -----------------

    def _get_cameras(self) -> dict[str, CameraModel]:
        if self._camera_provider is None:
            raise RuntimeError("No calibrated camera_provider configured for pure-RGB geometry.")
        cams = self._camera_provider()
        if not cams:
            raise RuntimeError("camera_provider returned no calibrated cameras.")
        return cams

    def _resolve_camera(self, cam: str | None = None, *, prefer_wrist: bool = False) -> CameraModel:
        cams = self._get_cameras()
        if cam is None:
            if prefer_wrist:
                for cand in ("cam_right_wrist", "right_wrist_view", "cam_left_wrist", "left_wrist_view"):
                    if cand in cams:
                        return cams[cand]
            for cand in ("cam_head", "face_view"):
                if cand in cams:
                    return cams[cand]
            return next(iter(cams.values()))
        key = str(cam).strip()
        aliases = {
            "head": ("cam_head", "face_view"),
            "cam_head": ("cam_head", "face_view"),
            "face_view": ("face_view", "cam_head"),
            "wrist": ("cam_right_wrist", "right_wrist_view", "cam_left_wrist", "left_wrist_view"),
            "right_wrist": ("cam_right_wrist", "right_wrist_view"),
            "cam_right_wrist": ("cam_right_wrist", "right_wrist_view"),
            "right_wrist_view": ("right_wrist_view", "cam_right_wrist"),
            "left_wrist": ("cam_left_wrist", "left_wrist_view"),
            "cam_left_wrist": ("cam_left_wrist", "left_wrist_view"),
            "left_wrist_view": ("left_wrist_view", "cam_left_wrist"),
        }
        if key in cams:
            return cams[key]
        for cand in aliases.get(key.lower(), ()):
            if cand in cams:
                return cams[cand]
        raise KeyError(f"Unknown camera {cam!r}; available: {list(cams.keys())}")

    @property
    def table_z(self) -> float:
        return self._table_z

    def set_table_z(self, z_m: float) -> float:
        """Update working tabletop surface height in world metres (for variable table heights)."""
        self._table_z = float(z_m)
        return self._table_z

    def ray_to_plane(
        self,
        u: float,
        v: float,
        z: float | None = None,
        cam: str | None = None,
        *,
        normalized: bool = True,
    ) -> tuple[float, float, float]:
        """Intersect calibrated camera ray at `(u, v)` ([0, 1000]) with horizontal plane `z` (default `table_z`)."""
        cm = self._resolve_camera(cam, prefer_wrist=False)
        z_plane = self._table_z if z is None else float(z)
        pt = cm.ray_to_plane(float(u), float(v), z_plane, normalized=normalized)
        return (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4))

    def anchor(
        self,
        name: str,
        u: float,
        v: float,
        *,
        z: float | None = None,
        height: float = 0.04,
        cam: str | None = None,
        u2: float | None = None,
        v2: float | None = None,
        span_mode: str = "long_axis",
        normalized: bool = True,
    ) -> dict[str, Any]:
        """Ground a named 3D object anchor in `scene[name]` from 2D image pointing `(u, v)` in `[0, 1000]`.

        - If `z` is omitted, projects onto `table_z + height/2` (grasp center height on the table).
        - If optional `(u2, v2)` is supplied (e.g. second end along the object's long axis),
          computes `grasp_yaw_deg` (narrow-side grasp orientation) and `span_m` automatically.
        - Stores the calibrated camera observation so `refine(name, u_wrist, v_wrist)` can triangulate
          exact 3D height `z` for elevated shelves, drawers, or unknown table heights.
        """
        cm = self._resolve_camera(cam, prefer_wrist=False)
        h_m = max(0.0, float(height))
        z_plane = (self._table_z + 0.5 * h_m) if z is None else float(z)
        p1 = cm.ray_to_plane(float(u), float(v), z_plane, normalized=normalized)

        grasp_yaw_deg = 0.0
        span_m: float | None = None
        uv2_rec: tuple[float, float] | None = None
        xyz_use = p1
        if u2 is not None and v2 is not None:
            p2 = cm.ray_to_plane(float(u2), float(v2), z_plane, normalized=normalized)
            grasp_yaw_deg, span_m = compute_grasp_yaw_deg(p1, p2, span_mode=span_mode)
            xyz_use = 0.5 * (p1 + p2)
            uv2_rec = (float(u2), float(v2))
            u_mid, v_mid = 0.5 * (float(u) + float(u2)), 0.5 * (float(v) + float(v2))
        else:
            u_mid, v_mid = float(u), float(v)

        rec = make_anchor_dict(
            name=str(name),
            xyz=xyz_use,
            z_plane=z_plane,
            height_m=h_m,
            grasp_yaw_deg=grasp_yaw_deg,
            span_m=span_m,
            camera=cm.name,
            uv=(u_mid, v_mid),
            uv2=uv2_rec,
            source="plane",
        )
        self._anchor_store[str(name)] = rec
        self._anchor_obs[str(name)] = [(cm, u_mid, v_mid)]
        return rec

    def refine(
        self,
        name: str,
        u: float,
        v: float,
        *,
        cam: str | None = None,
        normalized: bool = True,
    ) -> dict[str, Any]:
        """Triangulate an existing `scene[name]` anchor with a second-view observation `(u, v)` (default wrist cam)."""
        key = str(name)
        if key not in self._anchor_obs or key not in self._anchor_store:
            raise KeyError(f"Anchor {name!r} not found; call anchor({name!r}, u, v) first. Known: {list(self._anchor_store.keys())}")
        cm = self._resolve_camera(cam, prefer_wrist=True)
        obs = [*self._anchor_obs[key], (cm, float(u), float(v))]
        tri = triangulate_observations(obs, normalized=normalized)
        prev = self._anchor_store[key]
        h_m = float(prev.get("lwh_m", (0.05, 0.05, 0.04))[2])
        rec = make_anchor_dict(
            name=key,
            xyz=tri.xyz,
            z_plane=None,
            height_m=h_m,
            grasp_yaw_deg=float(prev.get("grasp_yaw_deg", 0.0)),
            span_m=float(prev.get("lwh_m", (0.05, 0.05, 0.04))[0]),
            camera=cm.name,
            uv=(float(u), float(v)),
            source="triangulated",
            residual_m=tri.residual_m,
            ray_angle_deg=tri.ray_angle_deg,
        )
        if tri.warning:
            rec["warning"] = tri.warning
            print(f"[refine:{key}] warning={tri.warning} xyz={tri.xyz} angle={tri.ray_angle_deg:.1f}deg res={tri.residual_m:.4f}m")
        self._anchor_store[key] = rec
        self._anchor_obs[key] = obs
        return rec

    def triangulate(
        self,
        observations: Sequence[tuple[str, float, float]],
        *,
        normalized: bool = True,
    ) -> dict[str, Any]:
        """Triangulate 3D world point from 2+ `(cam_name, u, v)` pairs in the current camera poses."""
        obs = [(self._resolve_camera(c), float(u), float(v)) for c, u, v in observations]
        return triangulate_observations(obs, normalized=normalized).to_dict()

    def project(self, target: Any, cam: str | None = None) -> dict[str, Any]:
        """Project a 3D world point or `scene[name]` anchor into camera `cam`."""
        if isinstance(target, str):
            if target not in self._anchor_store:
                raise KeyError(f"Anchor {target!r} not in scene (available: {list(self._anchor_store.keys())})")
            pt = _extract_xyz(self._anchor_store[target])
        else:
            pt = _extract_xyz(target)
        cm = self._resolve_camera(cam, prefer_wrist=False)
        return cm.project(pt).to_dict()

    def epipolar(
        self,
        target: str | tuple[float, float],
        dst_cam: str | None = None,
        *,
        src_cam: str | None = None,
        z_range: tuple[float, float] | None = None,
        n_samples: int = 21,
    ) -> list[dict[str, float]]:
        """Project the depth epipolar line of an anchor or `(u, v)` from `src_cam` onto `dst_cam`.

        Also queues the polyline to be rendered on the next observation of `dst_cam`.
        """
        cm_dst = self._resolve_camera(dst_cam, prefer_wrist=True)
        if isinstance(target, str):
            if target not in self._anchor_obs:
                raise KeyError(f"Anchor {target!r} not found (available: {list(self._anchor_obs.keys())})")
            cm_src, u_src, v_src = self._anchor_obs[target][0]
            label = target
        else:
            cm_src = self._resolve_camera(src_cam, prefer_wrist=False)
            u_src, v_src = float(target[0]), float(target[1])
            label = "ray"
        z_lo, z_hi = z_range if z_range is not None else (self._table_z - 0.02, self._table_z + 0.38)
        samples = epipolar_polyline(cm_src, u_src, v_src, cm_dst, z_min=z_lo, z_max=z_hi, n_samples=n_samples)
        # Store the live ray spec so the overlay always projects into the POST-MOVE camera pose
        self._epipolar_guides.setdefault(cm_dst.name, {})[label] = (cm_src, u_src, v_src, z_lo, z_hi, n_samples)
        return samples

    def consume_epipolar_guides(
        self, cam_name: str, cam_model: CameraModel | None = None
    ) -> dict[str, list[dict[str, float]]]:
        """Return and clear pending epipolar guides for `cam_name`, re-projected to `cam_model` if provided."""
        pending = self._epipolar_guides.pop(str(cam_name), {})
        if not pending:
            return {}
        cm_dst = cam_model if cam_model is not None else self._resolve_camera(cam_name, prefer_wrist=True)
        return {
            label: epipolar_polyline(cm_src, u_src, v_src, cm_dst, z_min=z_lo, z_max=z_hi, n_samples=n_samples)
            for label, (cm_src, u_src, v_src, z_lo, z_hi, n_samples) in pending.items()
        }

    def descend_until_contact(
        self,
        arm: str,
        dz_max: float = -0.12,
        step_m: float = 0.015,
        rpy: Sequence[float] | None = None,
        *,
        dz: float | None = None,
        max_desc: float | None = None,
        max_dist_m: float | None = None,
        max_depth: float | None = None,
        update_table_z: bool = False,
        **_extra_kwargs: Any,
    ) -> MoveResult:
        """Descend `arm` vertically in small steps until contact/block is detected (or `dz_max` reached)."""
        for alias in (dz, max_desc, max_dist_m, max_depth):
            if alias is not None:
                dz_max = float(alias)
                break
        short, full = _norm_arm(arm, self._allowed_arms)
        total = abs(float(dz_max))
        step = max(0.005, abs(float(step_m)))
        n_steps = max(1, int(math.ceil(total / step)))
        last_res: MoveResult | None = None
        for _ in range(n_steps):
            last_res = self.delta(short, (0.0, 0.0, -step), drpy=None, mode="linear")
            if rpy is not None:
                last_res = self.move(short, last_res.final_xyz, rpy=rpy, mode="linear")
            contact = bool(last_res.blocked) or (self._contact_fn is not None and bool(self._contact_fn(full)))
            if contact or last_res.truncated:
                if update_table_z:
                    self._table_z = float(last_res.final_xyz[2])
                print(f"[contact:{short}] z={last_res.final_xyz[2]:.4f}m blocked={last_res.blocked}")
                return last_res
        assert last_res is not None
        return last_res


class MidRoboArmToolkit(ArmToolkit):
    """Persistent sandboxed Python REPL exposing MidRobo Unified Python API (`rgb_only=True` strips depth/3D perception)."""

    def __init__(
        self,
        robo: RobodojoRobot,
        *,
        workspace: Path,
        max_turns: int | None = None,
        episode_end: str = "finish",
        scene_provider: Callable[[], dict[str, dict[str, Any]]] | None = None,
        dual_move_fn: Callable[..., DualMoveResult] | None = None,
        gripper_max_width_m: float = 0.09,
        rgb_only: bool = True,
        camera_provider: Callable[[], dict[str, CameraModel]] | None = None,
        table_z: float = 0.765,
        contact_fn: Callable[[str], bool] | None = None,
    ) -> None:
        super().__init__(robo, workspace=workspace, max_turns=max_turns, episode_end=episode_end)
        self._rgb_only = bool(rgb_only)
        self.midrobo_robot = MidRoboRobot(
            robo,
            scene_provider=None if self._rgb_only else scene_provider,
            dual_move_fn=dual_move_fn,
            gripper_max_width_m=gripper_max_width_m,
            rgb_only=self._rgb_only,
            camera_provider=camera_provider,
            table_z=table_z,
            contact_fn=contact_fn,
        )
        if self._rgb_only:
            self._scene_cache: SceneProxyDict | None = SceneProxyDict(
                lambda: self.midrobo_robot._anchor_store, self.midrobo_robot._anchor_store
            )
        else:
            self._scene_cache = SceneProxyDict(scene_provider)
        self._done_called: bool = False

        def done(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            self._done_called = True
            print("[done] Episode finish signaled.")
            return {"done": True}

        # Expose MidRobo training API; remove raw `robo` so model emits 100% MidRobo-style code
        self._globals.pop("robo", None)
        api_globals: dict[str, Any] = {
            "robot": self.midrobo_robot,
            "offset": offset,
            "lerp": lerp,
            "bezier": bezier,
            "lerp_rpy": lerp_rpy,
            "done": done,
            "finish": done,
        }
        if self._rgb_only and camera_provider is not None:
            def _offset_rgb(
                ref: Any,
                dx: float = 0.0,
                dy: float = 0.0,
                dz: float = 0.0,
                **kwargs: Any,
            ) -> tuple[float, float, float]:
                if ref is None:
                    raise ValueError(
                        "Pure-RGB mode: offset(None, ...) is DISABLED because raw 3D coordinates are not given. "
                        "NEVER pass pixel/normalized coordinates or anchor() into offset(None, ...). "
                        "Instead call `obj = anchor('name', u, v, height=0.05)` with [0, 1000] image ruler coords, "
                        "then call `offset(obj, dx, dy, dz)`!"
                    )
                return offset(ref, dx, dy, dz, **kwargs)

            def _anchor(*args: Any, **kwargs: Any) -> dict[str, Any]:
                rec = self.midrobo_robot.anchor(*args, **kwargs)
                if self._scene_cache is not None:
                    self._scene_cache.refresh()
                return rec

            def _refine(*args: Any, **kwargs: Any) -> dict[str, Any]:
                rec = self.midrobo_robot.refine(*args, **kwargs)
                if self._scene_cache is not None:
                    self._scene_cache.refresh()
                return rec

            api_globals.update(
                {
                    "offset": _offset_rgb,
                    "scene": self._scene_cache,
                    "anchor": _anchor,
                    "refine": _refine,
                    "project": self.midrobo_robot.project,
                    "epipolar": self.midrobo_robot.epipolar,
                    "ray_to_plane": self.midrobo_robot.ray_to_plane,
                    "triangulate": self.midrobo_robot.triangulate,
                    "set_table_z": self.midrobo_robot.set_table_z,
                    "descend_until_contact": self.midrobo_robot.descend_until_contact,
                }
            )
        elif not self._rgb_only:
            def perceive_scene() -> SceneProxyDict:
                sc = SceneProxyDict(scene_provider)
                sc.refresh()
                self._scene_cache = sc
                self._globals["scene"] = sc
                return sc

            api_globals["perceive_scene"] = perceive_scene
            api_globals["scene"] = self._scene_cache
        self._globals.update(api_globals)


def build_midrobo_system_prompt(
    *,
    bench: str,
    robot_desc: str,
    arms: Sequence[str],
    cameras: Sequence[str],
    table_z: float,
    gripper_max_width_m: float,
    max_calls: int,
    extra_notes: str = "",
    rgb_only: bool = True,
) -> str:
    """Build a clean, de-tagged natural prompt teaching MidRobo Unified Python API (`rgb_only=True` omits all depth/3D tools)."""
    is_dual = len(arms) == 2
    arm_str = ", ".join(repr(a) for a in arms)
    cam_str = ", ".join(repr(c) for c in cameras)
    dual_doc = (
        "- `robot.move_both((pt_l, rpy_l, mode_l), (pt_r, rpy_r, mode_r))` -> `DualMoveResult(ok, left, right, err, hint)`. "
        "Use this whenever lifting, holding, or coordinating an object with both arms simultaneously.\n"
        if is_dual
        else ""
    )
    if rgb_only:
        return (
            f"You are an expert robotic manipulation programmer operating on {bench} ({robot_desc}) using PURE RGB cameras "
            "and robot proprioception only (no external 3D object detector).\n"
            f"World coordinate frame: x runs from the robot's left (-x) to right (+x), y points forward away from the robot (+y), "
            f"z points up (+z), and the tabletop surface sits at z = {table_z:.3f} m. Available arms: [{arm_str}]. "
            f"Available RGB cameras: [{cam_str}]. Maximum gripper opening width: {gripper_max_width_m:.3f} m.\n\n"
            "Gripper orientation convention `rpy=(roll_deg, pitch_deg, yaw_deg)` (commanded `rpy` and reported `rpy_deg` match identically):\n"
            "- `pitch=0` points forward horizontally; `pitch=90` points straight down toward the table.\n"
            "- `yaw=0` points forward (+y), `yaw=+90` points toward the robot's left (-x); for top-down grasps use `rpy=(0.0, 90.0, yaw_deg)`.\n"
            "- `roll=0` keeps fingers level/side-by-side.\n\n"
            "You control the robot through a persistent Python REPL (`python(code)` tool, variables and helpers persist across calls, "
            f"budget up to {max_calls} calls) and end the episode by calling `finish(status, summary)`.\n\n"
            "Preloaded MidRobo Pure-RGB Python API:\n"
            "- `offset(ref, dx, dy, dz)` -> returns 3D point `(x+dx, y+dy, z+dz)` relative to an `(x,y,z)` tuple (e.g. `robot.state()['R']['xyz_m']`) or an `anchor()` dict (`offset(None, ...)` is disabled in Pure-RGB mode).\n"
            "- `lerp(a, b, t)`, `bezier(a, via, b, t)`, `lerp_rpy(r1, r2, t)` -> trajectory interpolation helpers for smooth `for`-loop waypoints.\n"
            "- `robot.move(arm, target, rpy=(r, p, y), mode='linear'|'plan'|'auto')` -> moves grasp point while preserving current gripper state; "
            "returns `MoveResult(arm, ok, final_xyz, rpy_deg, dist_m, orient_err_deg, blocked, err, hint, steps, truncated)`.\n"
            f"{dual_doc}"
            "- `robot.delta(arm, dxyz, drpy=None, mode='linear')` -> moves incrementally by `dxyz=(dx, dy, dz)` relative to the arm's current TCP.\n"
            "- `robot.open(arm)` / `robot.close(arm)` / `robot.width(arm, width_m)` -> opens/closes gripper and returns "
            "`GripperResult(arm, ok, commanded, opening, holding, width_m, truncated)`.\n"
            "- `robot.home(arm='both')` -> returns arm(s) to starting posture.\n"
            "- `robot.state()` -> returns current TCP `xyz_m`, `rpy_deg`, and `opening` for each arm.\n"
            "- `robot.show(cam='cam_head')` -> attaches the latest RGB camera image to this turn's feedback for visual servoing and verification.\n\n"
            "Working style and reasoning contract:\n"
            "1. Before each `python(code)` call, write a brief, natural 1-3 sentence reasoning message grounded in the RGB views "
            "and current TCP coordinates from `robot.state()`.\n"
            "2. Start by checking `robot.state()` and moving smoothly in closed loop using RGB visual feedback (`robot.show(...)`), "
            "switching to wrist camera(s) when aligning fine grasps or placements.\n"
            "3. Gate grasps on `res.ok` and verify `g.holding` after `robot.close(arm)`. If a move returns `ok=False`, read `res.err` / `res.hint` "
            "(e.g. adjust pitch/height or switch `mode='plan'`) and recover.\n"
            "4. Use `for` loops with `lerp`/`bezier` for multi-waypoint motions when clearing obstacles or placing smoothly.\n"
            "5. Visually confirm completion with `robot.show('cam_head')` before calling `finish('success', ...)`."
            + (f"\n\n{extra_notes}" if extra_notes else "")
        )
    return (
        f"You are an expert robotic manipulation programmer operating on {bench} ({robot_desc}).\n"
        f"World coordinate frame: x runs from the robot's left (-x) to right (+x), y points forward away from the robot (+y), "
        f"z points up (+z), and the tabletop surface sits at z = {table_z:.3f} m. Available arms: [{arm_str}]. "
        f"Available cameras: [{cam_str}]. Maximum gripper opening width: {gripper_max_width_m:.3f} m.\n\n"
        "Gripper orientation convention `rpy=(roll_deg, pitch_deg, yaw_deg)` (commanded `rpy` and reported `rpy_deg` match identically):\n"
        "- `pitch=0` points forward horizontally; `pitch=90` points straight down toward the table.\n"
        "- `yaw=0` points forward (+y), `yaw=+90` points toward the robot's left (-x); for top-down grasps use `rpy=(0.0, 90.0, grasp_yaw_deg)`.\n"
        "- `roll=0` keeps fingers level/side-by-side.\n\n"
        "You control the robot through a persistent Python REPL (`python(code)` tool, variables and helpers persist across calls, "
        f"budget up to {max_calls} calls) and end the episode by calling `finish(status, summary)`.\n\n"
        "Preloaded MidRobo Python API:\n"
        "- `scene = perceive_scene()` -> returns a dict mapping visible object names to "
        "`{'xyz': (x,y,z), 'top_z': z, 'lwh_m': (l,w,h), 'grasp_yaw_deg': deg}` in the world frame (also binds `scene`).\n"
        "- `offset(ref, dx, dy, dz)` -> returns 3D point `(x+dx, y+dy, z+dz)` relative to a `scene['name']` entry, an `(x,y,z)` tuple, or `None` for absolute world coordinates.\n"
        "- `lerp(a, b, t)`, `bezier(a, via, b, t)`, `lerp_rpy(r1, r2, t)` -> trajectory interpolation helpers for smooth `for`-loop waypoints.\n"
        "- `robot.move(arm, target, rpy=(r, p, y), mode='linear'|'plan'|'auto')` -> moves grasp point while preserving current gripper state; "
        "returns `MoveResult(arm, ok, final_xyz, rpy_deg, dist_m, orient_err_deg, blocked, err, hint, steps, truncated)`.\n"
        f"{dual_doc}"
        "- `robot.open(arm)` / `robot.close(arm)` / `robot.width(arm, width_m)` -> opens/closes gripper and returns "
        "`GripperResult(arm, ok, commanded, opening, holding, width_m, truncated)`.\n"
        "- `robot.home(arm='both')` -> returns arm(s) to starting posture.\n"
        "- `robot.state()` -> returns current TCP `xyz_m`, `rpy_deg`, and `opening` for each arm.\n"
        "- `robot.locate(query, cam='cam_head')` -> locates an object by text phrase if you need a specific sub-part or updated pose after moving it.\n"
        "- `robot.back_project(row, col, cam='cam_head')` -> projects an image pixel `(row, col)` to a 3D surface point.\n"
        "- `robot.show(cam='cam_head')` -> attaches the latest camera image to this turn's feedback (use selectively to verify grasp/placement).\n\n"
        "Working style and reasoning contract:\n"
        "1. Before each `python(code)` call, write a brief, natural 1-3 sentence reasoning message (no rigid template headers or bracketed tags) "
        "describing what you observe visually, which arm/pose you are targeting, or how you are adapting to feedback.\n"
        "2. Start by calling `scene = perceive_scene()` (and `robot.state()` if helpful), then initialize object refs via `obj = scene['...']` "
        "and targets via `offset(obj, dx, dy, dz)`.\n"
        "3. Gate grasps on `res.ok` and verify `g.holding` after `robot.close(arm)`. If a move returns `ok=False`, read `res.err` / `res.hint` "
        "(e.g. adjust pitch/height or switch `mode='plan'`) and recover.\n"
        "4. Use `for` loops with `lerp`/`bezier` for multi-waypoint motions when clearing obstacles or placing smoothly.\n"
        "5. Visually confirm completion with `robot.show('cam_head')` before calling `finish('success', ...)`."
        + (f"\n\n{extra_notes}" if extra_notes else "")
    )
