"""Robot adapter interface and offline mock implementation."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from midrobo.primitives import canonicalize_rpy, pixel_to_plane_anchor


@dataclass
class ActionReceipt:
    ok: bool
    op: str
    arm: str | None = None
    pos: list[float] | None = None
    rpy: list[float] | None = None
    gripper: str | None = None
    holding: bool | None = None
    contact: bool | None = None
    err: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": self.ok, "op": self.op}
        if self.arm is not None:
            out["arm"] = self.arm
        if self.pos is not None:
            out["pos"] = [round(v, 4) for v in self.pos]
        if self.rpy is not None:
            out["rpy"] = [round(v, 2) for v in self.rpy]
        if self.gripper is not None:
            out["gripper"] = self.gripper
        if self.holding is not None:
            out["holding"] = self.holding
        if self.contact is not None:
            out["contact"] = self.contact
        if self.err is not None:
            out["err"] = self.err
        if self.detail:
            out["detail"] = self.detail
        return out

    def __repr__(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class RobotAdapter(ABC):
    """Subclass and implement ``move``, ``open``, ``close``, and ``state``."""

    done_called: bool = False

    @abstractmethod
    def move(
        self,
        arm: str,
        pos: Sequence[float],
        rpy: Sequence[float] | None = None,
        mode: str = "plan",
    ) -> ActionReceipt:
        pass

    @abstractmethod
    def open(self, arm: str | None = None) -> ActionReceipt:
        pass

    @abstractmethod
    def close(self, arm: str | None = None) -> ActionReceipt:
        pass

    @abstractmethod
    def state(self) -> dict[str, Any]:
        pass

    def move_both(
        self,
        left_cmd: Sequence[Any],
        right_cmd: Sequence[Any],
    ) -> tuple[ActionReceipt, ActionReceipt]:
        l_pos, l_rpy, l_mode = self._unpack_cmd(left_cmd)
        r_pos, r_rpy, r_mode = self._unpack_cmd(right_cmd)
        return (
            self.move("L", l_pos, rpy=l_rpy, mode=l_mode),
            self.move("R", r_pos, rpy=r_rpy, mode=r_mode),
        )

    def done(self) -> ActionReceipt:
        self.done_called = True
        return ActionReceipt(ok=True, op="done")

    def delta(
        self,
        arm: str,
        dxyz: Sequence[float],
        drpy: Sequence[float] = (0.0, 0.0, 0.0),
        mode: str = "linear",
    ) -> ActionReceipt:
        arms_map = self.state().get("arms", {})
        key = self._normalize_arm(arm, arms_map)
        if key not in arms_map:
            return ActionReceipt(ok=False, op="delta", arm=key, err=f"UNKNOWN_ARM:{key}")
        arm_st = arms_map[key]
        cur_pos = [float(v) for v in arm_st["xyz_m"]]
        cur_rpy = [float(v) for v in arm_st.get("rpy_deg", [0.0, 0.0, 0.0])]
        dx, dy, dz = (float(dxyz[0]), float(dxyz[1]), float(dxyz[2]))
        rx, ry, rz = (float(drpy[0]), float(drpy[1]), float(drpy[2]))
        target_pos = [cur_pos[0] + dx, cur_pos[1] + dy, cur_pos[2] + dz]
        target_rpy = canonicalize_rpy([cur_rpy[0] + rx, cur_rpy[1] + ry, cur_rpy[2] + rz])
        receipt = self.move(key, target_pos, rpy=target_rpy, mode=mode)
        return ActionReceipt(
            ok=receipt.ok,
            op="delta",
            arm=receipt.arm,
            pos=receipt.pos,
            rpy=receipt.rpy,
            gripper=receipt.gripper,
            holding=receipt.holding,
            contact=receipt.contact,
            err=receipt.err,
            detail=dict(receipt.detail),
        )

    def stroke(
        self,
        arm: str,
        pts: Sequence[Sequence[float]],
        z_draw: float,
        z_up: float,
        rpy: Sequence[float],
        speed: float = 0.65,
    ) -> ActionReceipt:
        _ = speed
        if not pts:
            return ActionReceipt(ok=False, op="stroke", arm=arm, err="EMPTY_STROKE")
        pts_2d = [[float(p[0]), float(p[1])] for p in pts]
        r = self.move(arm, [pts_2d[0][0], pts_2d[0][1], float(z_up)], rpy=rpy, mode="linear")
        if not r.ok:
            return r
        for xy in pts_2d:
            r = self.move(arm, [xy[0], xy[1], float(z_draw)], rpy=rpy, mode="linear")
            if not r.ok:
                return r
        return self.move(arm, [pts_2d[-1][0], pts_2d[-1][1], float(z_up)], rpy=rpy, mode="linear")

    def anchor(
        self,
        name: str,
        u: float,
        v: float,
        cam: str = "head",
        z: float | None = None,
        height: float | None = None,
    ) -> list[float] | dict[str, Any]:
        _ = (name, cam)
        return pixel_to_plane_anchor(u, v, z=z, height=height)

    def descend_until_contact(
        self,
        arm: str | None = None,
        step_z: float = -0.01,
        max_steps: int = 10,
        min_z: float = 0.72,
    ) -> ActionReceipt:
        arm_key = self._normalize_arm(arm, self.state().get("arms"))
        last: ActionReceipt | None = None
        for _ in range(max_steps):
            st = self.state()["arms"][arm_key]
            if st["xyz_m"][2] + step_z < min_z:
                break
            last = self.delta(arm_key, (0.0, 0.0, step_z), mode="linear")
            if not last.ok or last.contact:
                return last
        return last or ActionReceipt(ok=True, op="descend_until_contact", arm=arm_key)

    def reset(
        self,
        task: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        _ = (task, seed)
        self.done_called = False
        return self.state()

    def get_observations(self) -> dict[str, Any]:
        return {"images": {}, "state": self.state()}

    def compute_reward(self) -> tuple[float, bool, dict[str, Any]]:
        return (0.0, False, {})

    @staticmethod
    def _normalize_arm(
        arm: str | None,
        available: Sequence[str] | Mapping[str, Any] | None = None,
    ) -> str:
        avail = (
            list(available.keys())
            if isinstance(available, Mapping)
            else (list(available) if available is not None else [])
        )
        if arm is None:
            if len(avail) == 1:
                return avail[0]
            raise ValueError(f"arm must be specified when multiple arms exist; available: {sorted(avail)}")

        raw = str(arm).strip()
        if avail and raw in avail:
            return raw

        aliases = {
            "l": "L",
            "left": "L",
            "left_arm": "L",
            "r": "R",
            "right": "R",
            "right_arm": "R",
        }
        lower = raw.lower()
        mapped = aliases.get(lower, raw)
        if not avail:
            return mapped
        if mapped in avail:
            return mapped
        if len(avail) == 1 and lower in {"", "arm", "main", "default", *aliases}:
            return avail[0]
        raise ValueError(f"Unknown arm '{arm}'; available: {sorted(avail)}")

    @staticmethod
    def _unpack_cmd(cmd: Sequence[Any]) -> tuple[Sequence[float], Sequence[float] | None, str]:
        if len(cmd) == 1:
            return cmd[0], None, "plan"
        if len(cmd) == 2:
            return cmd[0], cmd[1], "plan"
        if len(cmd) >= 3:
            return cmd[0], cmd[1], str(cmd[2])
        raise ValueError(f"Invalid move_both command tuple: {cmd!r}")


class MockRobotAdapter(RobotAdapter):
    """Offline dry-run adapter for testing without hardware."""

    def __init__(
        self,
        *,
        arms: Sequence[str] = ("L", "R"),
        workspace_bounds: Mapping[str, tuple[float, float]] | None = None,
        control_frame: str = "world",
    ) -> None:
        self._init_arms = tuple(arms)
        self.control_frame = control_frame
        self.workspace_bounds = dict(
            workspace_bounds
            or {"x": (-0.60, 0.60), "y": (-0.45, 0.45), "z": (0.65, 1.35)}
        )
        self._arms: dict[str, dict[str, Any]] = {}
        self.action_log: list[ActionReceipt] = []
        self.stroke_count: int = 0
        self.done_called = False
        self.reset()

    def reset(
        self,
        task: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        _ = (task, seed)
        defaults = {
            "L": ([-0.25, -0.05, 0.95], [0.0, 30.0, 0.0]),
            "R": ([0.25, -0.05, 0.95], [0.0, 30.0, 0.0]),
        }
        self._arms = {}
        for arm in self._init_arms:
            xyz, rpy = defaults.get(arm, ([0.0, 0.0, 0.95], [0.0, 30.0, 0.0]))
            self._arms[arm] = {
                "frame": self.control_frame,
                "xyz_m": list(xyz),
                "rpy_deg": list(rpy),
                "gripper": "open",
                "holding": False,
            }
        self.done_called = False
        self.action_log = []
        self.stroke_count = 0
        return self.state()

    def _record(self, receipt: ActionReceipt) -> ActionReceipt:
        self.action_log.append(receipt)
        return receipt

    def _arm(self, arm: str | None) -> tuple[str, dict[str, Any]]:
        key = self._normalize_arm(arm, self._arms)
        return key, self._arms[key]

    def move(
        self,
        arm: str,
        pos: Sequence[float],
        rpy: Sequence[float] | None = None,
        mode: str = "plan",
    ) -> ActionReceipt:
        arm_key, st = self._arm(arm)
        xyz = [round(float(pos[i]), 6) for i in range(3)]
        target_rpy = list(canonicalize_rpy(rpy)) if rpy is not None else list(st["rpy_deg"])
        for axis, val in zip(("x", "y", "z"), xyz):
            lo, hi = self.workspace_bounds[axis]
            if not (lo <= val <= hi):
                return self._record(
                    ActionReceipt(
                        ok=False,
                        op="move",
                        arm=arm_key,
                        pos=list(st["xyz_m"]),
                        rpy=list(st["rpy_deg"]),
                        gripper=st["gripper"],
                        holding=st["holding"],
                        err=f"WORKSPACE_LIMIT({axis}={val:.3f})",
                    )
                )
        st["xyz_m"] = xyz
        st["rpy_deg"] = target_rpy
        return self._record(
            ActionReceipt(
                ok=True,
                op="move",
                arm=arm_key,
                pos=list(xyz),
                rpy=list(target_rpy),
                gripper=st["gripper"],
                holding=st["holding"],
                detail={"mode": mode},
            )
        )

    def delta(
        self,
        arm: str,
        dxyz: Sequence[float],
        drpy: Sequence[float] = (0.0, 0.0, 0.0),
        mode: str = "linear",
    ) -> ActionReceipt:
        arm_key, st = self._arm(arm)
        new_pos = [st["xyz_m"][i] + float(dxyz[i]) for i in range(3)]
        new_rpy = [st["rpy_deg"][i] + float(drpy[i]) for i in range(3)]
        return self.move(arm_key, new_pos, rpy=new_rpy, mode=mode)

    def stroke(
        self,
        arm: str,
        pts: Sequence[Sequence[float]],
        z_draw: float,
        z_up: float,
        rpy: Sequence[float],
        speed: float = 0.65,
    ) -> ActionReceipt:
        arm_key, st = self._arm(arm)
        if not pts:
            return self._record(ActionReceipt(ok=False, op="stroke", arm=arm_key, err="EMPTY_STROKE"))
        pts_2d = [[float(p[0]), float(p[1])] for p in pts]
        target_rpy = list(canonicalize_rpy(rpy))
        first_xy, last_xy = pts_2d[0], pts_2d[-1]

        r = self.move(arm_key, [first_xy[0], first_xy[1], float(z_up)], rpy=target_rpy, mode="linear")
        if not r.ok:
            return r
        r = self.move(arm_key, [first_xy[0], first_xy[1], float(z_draw)], rpy=target_rpy, mode="path")
        if not r.ok:
            return r

        st["xyz_m"] = [round(last_xy[0], 6), round(last_xy[1], 6), round(float(z_draw), 6)]
        st["rpy_deg"] = list(target_rpy)
        self.stroke_count += 1
        self._record(
            ActionReceipt(
                ok=True,
                op="move_path",
                arm=arm_key,
                pos=list(st["xyz_m"]),
                rpy=list(target_rpy),
                gripper=st["gripper"],
                holding=st["holding"],
                detail={"num_waypoints": len(pts_2d), "speed": float(speed)},
            )
        )
        return self.move(arm_key, [last_xy[0], last_xy[1], float(z_up)], rpy=target_rpy, mode="linear")

    def open(self, arm: str | None = None) -> ActionReceipt:
        arm_key, st = self._arm(arm)
        st["gripper"] = "open"
        st["holding"] = False
        return self._record(
            ActionReceipt(
                ok=True,
                op="open",
                arm=arm_key,
                pos=list(st["xyz_m"]),
                rpy=list(st["rpy_deg"]),
                gripper="open",
                holding=False,
            )
        )

    def close(self, arm: str | None = None) -> ActionReceipt:
        arm_key, st = self._arm(arm)
        st["gripper"] = "closed"
        st["holding"] = True
        return self._record(
            ActionReceipt(
                ok=True,
                op="close",
                arm=arm_key,
                pos=list(st["xyz_m"]),
                rpy=list(st["rpy_deg"]),
                gripper="closed",
                holding=True,
            )
        )

    def state(self) -> dict[str, Any]:
        return {
            "done": self.done_called,
            "arms": {
                arm: {
                    "frame": st["frame"],
                    "gripper": st["gripper"],
                    "xyz_m": [round(v, 4) for v in st["xyz_m"]],
                    "rpy_deg": [round(v, 2) for v in st["rpy_deg"]],
                    "holding": st["holding"],
                }
                for arm, st in self._arms.items()
            },
        }
