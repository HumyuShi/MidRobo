"""Unified Pure-RGB Multi-View Geometry Core for Pure-RGB Calibrated Anchor-RUA.

Zero GPU, zero external perception models, zero OpenCV dependency — pure NumPy + stdlib math
(< 0.2 ms per call on CPU). Designed to unify:
  1. Simulation benchmarks (LIBERO, LIBERO-Plus/RoboLab, RoboTwin 2.0, RoboDojo) using
     OpenGL camera-to-world extrinsics (+X right, +Y up, -Z forward).
  2. Physical robot cameras using OpenCV optical frames (+X right, +Y down, +Z forward),
     calibrated pinhole distortion (k1, k2, p1, p2[, k3]) and Kannala-Brandt
     equidistant fisheye lenses (wrist cameras k1..k4).

Coordinate conventions:
  - Normalized image coordinates `(u, v)` in `[0, 1000]`:
      `u = 0` left edge -> `u = 1000` right edge  (`col = (u / 1000.0) * width`)
      `v = 0` top edge  -> `v = 1000` bottom edge (`row = (v / 1000.0) * height`)
  - Internal camera frame is OpenCV optical (+X right, +Y down, +Z forward).
  - World frame is the host robot's canonical frame (+X right, +Y forward, +Z up for PyRUA-Lean;
    or URDF world frame for physical robots).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# OpenGL (+X right, +Y up, -Z forward) <-> OpenCV (+X right, +Y down, +Z forward)
_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def wrap_deg_180(deg: float) -> float:
    """Wrap angle in degrees into [-180, 180)."""
    return ((float(deg) + 180.0) % 360.0) - 180.0


def wrap_deg_90(deg: float) -> float:
    """Wrap symmetric two-finger gripper yaw into [-90, 90)."""
    w = ((float(deg) + 90.0) % 180.0) - 90.0
    return w


@dataclass(frozen=True)
class ProjectionResult:
    """Result of projecting a 3D world point into a camera."""

    u: float
    v: float
    col: float
    row: float
    depth_m: float
    in_bounds: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "u": round(self.u, 1),
            "v": round(self.v, 1),
            "col": round(self.col, 1),
            "row": round(self.row, 1),
            "depth_m": round(self.depth_m, 4),
            "in_bounds": bool(self.in_bounds),
        }


@dataclass(frozen=True)
class TriangulationResult:
    """Result of multi-view ray triangulation."""

    xyz: tuple[float, float, float]
    residual_m: float
    ray_angle_deg: float
    per_cam_reproj_px: tuple[float, ...]
    valid: bool
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "xyz": self.xyz,
            "residual_m": round(self.residual_m, 4),
            "ray_angle_deg": round(self.ray_angle_deg, 2),
            "per_cam_reproj_px": [round(e, 2) for e in self.per_cam_reproj_px],
            "valid": bool(self.valid),
            "warning": self.warning,
        }


@dataclass(frozen=True)
class CameraModel:
    """Calibrated RGB camera supporting pinhole (plumb_bob) and Kannala-Brandt fisheye lenses."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_world_cam: np.ndarray  # 4x4 camera-to-world in OpenCV optical frame (+X right, +Y down, +Z forward)
    model: str = "pinhole"  # "pinhole" or "fisheye"
    distortion: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.model not in ("pinhole", "fisheye"):
            raise ValueError(f"Unsupported camera model {self.model!r}; expected 'pinhole' or 'fisheye'")
        T = np.asarray(self.T_world_cam, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"T_world_cam must be 4x4, got {T.shape}")
        object.__setattr__(self, "T_world_cam", T)
        object.__setattr__(self, "distortion", tuple(float(c) for c in self.distortion))

    # -- constructors -----------------------------------------------------------------------

    @classmethod
    def from_opencv_pose(
        cls,
        name: str,
        width: int,
        height: int,
        intrinsics: Sequence[float] | np.ndarray,
        T_world_cam_cv: np.ndarray,
        *,
        model: str = "pinhole",
        distortion: Sequence[float] = (),
    ) -> CameraModel:
        """Build from OpenCV optical pose (+X right, +Y down, +Z forward) and (fx, fy, cx, cy) or 3x3 K."""
        arr = np.asarray(intrinsics, dtype=np.float64)
        if arr.shape == (3, 3):
            fx, fy, cx, cy = float(arr[0, 0]), float(arr[1, 1]), float(arr[0, 2]), float(arr[1, 2])
        elif arr.size == 4:
            fx, fy, cx, cy = (float(arr.flat[i]) for i in range(4))
        else:
            raise ValueError(f"intrinsics must be 4-tuple (fx,fy,cx,cy) or 3x3 matrix, got shape {arr.shape}")
        return cls(
            name=str(name),
            width=int(width),
            height=int(height),
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            T_world_cam=np.asarray(T_world_cam_cv, dtype=np.float64),
            model=str(model),
            distortion=tuple(float(c) for c in distortion),
        )

    @classmethod
    def from_opengl_pose(
        cls,
        name: str,
        width: int,
        height: int,
        intrinsics: Sequence[float] | np.ndarray,
        T_world_cam_gl: np.ndarray,
        *,
        model: str = "pinhole",
        distortion: Sequence[float] = (),
    ) -> CameraModel:
        """Build from OpenGL camera-to-world pose (+X right, +Y up, -Z forward), e.g. MuJoCo/PyRUA-Lean."""
        T_cv = np.asarray(T_world_cam_gl, dtype=np.float64) @ _GL_TO_CV
        return cls.from_opencv_pose(
            name=name,
            width=width,
            height=height,
            intrinsics=intrinsics,
            T_world_cam_cv=T_cv,
            model=model,
            distortion=distortion,
        )

    @classmethod
    def from_pyrua_view(cls, name: str, view: dict[str, Any]) -> CameraModel:
        """Build directly from a PyRUA-Lean `scene.view(camera)` dict."""
        if "intrinsic_matrix" not in view or "extrinsic_matrix" not in view:
            raise ValueError(f"Camera view {name!r} is missing intrinsic_matrix or extrinsic_matrix")
        shape = view.get("shape")
        if shape is not None:
            height, width = int(shape[0]), int(shape[1])
        else:
            color = view["color"]
            height, width = int(color.shape[0]), int(color.shape[1])
        return cls.from_opengl_pose(
            name=name,
            width=width,
            height=height,
            intrinsics=np.asarray(view["intrinsic_matrix"], dtype=np.float64),
            T_world_cam_gl=np.asarray(view["extrinsic_matrix"], dtype=np.float64),
            model=str(view.get("camera_model", "pinhole")),
            distortion=tuple(view.get("distortion", ())),
        )

    @classmethod
    def from_sensor_spec(
        cls,
        name: str,
        sensor: Any,
        T_world_cam_cv: np.ndarray,
    ) -> CameraModel:
        """Build directly from a calibrated sensor spec (resolution, intrinsics, model, distortion) and `T_world_cam_cv`."""
        width, height = int(sensor.resolution[0]), int(sensor.resolution[1])
        return cls.from_opencv_pose(
            name=name,
            width=width,
            height=height,
            intrinsics=sensor.intrinsics,
            T_world_cam_cv=T_world_cam_cv,
            model=str(sensor.model),
            distortion=tuple(sensor.distortion),
        )

    # -- pixel / normalized coordinate conversions -----------------------------------------

    def norm_to_px(self, u: float, v: float) -> tuple[float, float]:
        """Convert normalized [0, 1000] coordinates (u horizontal, v vertical) to pixel (col, row)."""
        return (float(u) * self.width / 1000.0, float(v) * self.height / 1000.0)

    def px_to_norm(self, col: float, row: float) -> tuple[float, float]:
        """Convert pixel (col, row) to normalized [0, 1000] coordinates (u, v)."""
        return (float(col) * 1000.0 / self.width, float(row) * 1000.0 / self.height)

    # -- lens model: exact forward projection & exact Newton-Raphson undistortion ----------

    def _distort_cam_point(self, p_cam: np.ndarray) -> tuple[float, float]:
        """Map a 3D point in OpenCV optical frame (z > 0) to pixel (col, row).

        Matches `cv2.projectPoints` (pinhole) and `cv2.fisheye.projectPoints` (Kannala-Brandt)
        """
        x_c, y_c, z_c = float(p_cam[0]), float(p_cam[1]), float(p_cam[2])
        if self.model == "fisheye":
            rho = math.hypot(x_c, y_c)
            theta = math.atan2(rho, z_c)
            k1 = self.distortion[0] if len(self.distortion) > 0 else 0.0
            k2 = self.distortion[1] if len(self.distortion) > 1 else 0.0
            k3 = self.distortion[2] if len(self.distortion) > 2 else 0.0
            k4 = self.distortion[3] if len(self.distortion) > 3 else 0.0
            t2 = theta * theta
            theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            scale = (theta_d / rho) if rho > 1e-12 else 1.0
            xd = x_c * scale
            yd = y_c * scale
        else:
            a = x_c / z_c
            b = y_c / z_c
            if self.distortion:
                k1 = self.distortion[0] if len(self.distortion) > 0 else 0.0
                k2 = self.distortion[1] if len(self.distortion) > 1 else 0.0
                p1 = self.distortion[2] if len(self.distortion) > 2 else 0.0
                p2 = self.distortion[3] if len(self.distortion) > 3 else 0.0
                k3 = self.distortion[4] if len(self.distortion) > 4 else 0.0
                r2 = a * a + b * b
                radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                xd = a * radial + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a)
                yd = b * radial + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b
            else:
                xd, yd = a, b
        return (self.fx * xd + self.cx, self.fy * yd + self.cy)

    def undistort_ray_cam(self, col: float, row: float) -> np.ndarray:
        """Exact unit ray direction in OpenCV optical frame for distorted pixel (col, row)."""
        xd = (float(col) - self.cx) / self.fx
        yd = (float(row) - self.cy) / self.fy

        if self.model == "fisheye":
            theta_d = math.hypot(xd, yd)
            if theta_d < 1e-12:
                return np.array([0.0, 0.0, 1.0], dtype=np.float64)
            k1 = self.distortion[0] if len(self.distortion) > 0 else 0.0
            k2 = self.distortion[1] if len(self.distortion) > 1 else 0.0
            k3 = self.distortion[2] if len(self.distortion) > 2 else 0.0
            k4 = self.distortion[3] if len(self.distortion) > 3 else 0.0
            # Newton-Raphson inversion of theta_d = theta * (1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8)
            theta = theta_d
            for _ in range(10):
                t2 = theta * theta
                f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
                df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
                if abs(df) < 1e-12:
                    break
                step = f / df
                theta -= step
                if abs(step) < 1e-12:
                    break
            sin_t = math.sin(theta)
            cos_t = math.cos(theta)
            ray = np.array([sin_t * (xd / theta_d), sin_t * (yd / theta_d), cos_t], dtype=np.float64)
            return ray / float(np.linalg.norm(ray))

        # Pinhole with optional OpenCV plumb_bob (k1, k2, p1, p2, k3)
        a, b = xd, yd
        if self.distortion:
            k1 = self.distortion[0] if len(self.distortion) > 0 else 0.0
            k2 = self.distortion[1] if len(self.distortion) > 1 else 0.0
            p1 = self.distortion[2] if len(self.distortion) > 2 else 0.0
            p2 = self.distortion[3] if len(self.distortion) > 3 else 0.0
            k3 = self.distortion[4] if len(self.distortion) > 4 else 0.0
            for _ in range(10):
                r2 = a * a + b * b
                radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                dx_t = 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a)
                dy_t = p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b
                a_new = (xd - dx_t) / max(radial, 1e-9)
                b_new = (yd - dy_t) / max(radial, 1e-9)
                if abs(a_new - a) + abs(b_new - b) < 1e-12:
                    a, b = a_new, b_new
                    break
                a, b = a_new, b_new
        ray = np.array([a, b, 1.0], dtype=np.float64)
        return ray / float(np.linalg.norm(ray))

    # -- world-frame geometry --------------------------------------------------------------

    def ray(self, u: float, v: float, *, normalized: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return `(origin_world, dir_world_unit)` for image coordinate `(u, v)`.

        If `normalized=True`, `(u, v)` are in `[0, 1000]`; else raw pixel `(col, row)`.
        """
        col, row = self.norm_to_px(u, v) if normalized else (float(u), float(v))
        d_cam = self.undistort_ray_cam(col, row)
        origin = self.T_world_cam[:3, 3].copy()
        d_world = self.T_world_cam[:3, :3] @ d_cam
        d_world = d_world / float(np.linalg.norm(d_world))
        return origin, d_world

    def project(self, pt_world: Sequence[float], *, margin_px: float = 0.0) -> ProjectionResult:
        """Project a 3D world point into this camera."""
        p_w = np.asarray(pt_world, dtype=np.float64).reshape(3)
        R = self.T_world_cam[:3, :3]
        t = self.T_world_cam[:3, 3]
        p_cam = R.T @ (p_w - t)
        depth_m = float(p_cam[2])
        if self.model != "fisheye" and depth_m <= 1e-5:
            return ProjectionResult(u=float("nan"), v=float("nan"), col=float("nan"), row=float("nan"), depth_m=depth_m, in_bounds=False)
        if self.model == "fisheye" and float(np.linalg.norm(p_cam)) <= 1e-6:
            return ProjectionResult(u=float("nan"), v=float("nan"), col=float("nan"), row=float("nan"), depth_m=depth_m, in_bounds=False)
        col, row = self._distort_cam_point(p_cam)
        u, v = self.px_to_norm(col, row)
        in_bounds = (
            depth_m > 0.01
            and (-margin_px <= col < self.width + margin_px)
            and (-margin_px <= row < self.height + margin_px)
        )
        return ProjectionResult(u=u, v=v, col=col, row=row, depth_m=depth_m, in_bounds=in_bounds)

    def ray_to_plane(self, u: float, v: float, z_plane: float, *, normalized: bool = True) -> np.ndarray:
        """Intersect the ray through `(u, v)` with the horizontal world plane `z = z_plane`."""
        origin, direction = self.ray(u, v, normalized=normalized)
        dz = float(direction[2])
        if abs(dz) < 1e-4:
            raise ValueError(
                f"Ray at ({u:.1f}, {v:.1f}) on {self.name} is nearly horizontal (dir_z={dz:.4f}); "
                f"cannot intersect z={z_plane:.3f}"
            )
        t = (float(z_plane) - float(origin[2])) / dz
        if t <= 0.02:
            raise ValueError(
                f"Ray at ({u:.1f}, {v:.1f}) on {self.name} points away from z={z_plane:.3f} "
                f"(t={t:.3f} m; camera z={origin[2]:.3f}, dir_z={dz:.3f})"
            )
        if t > 5.0:
            raise ValueError(
                f"Ray at ({u:.1f}, {v:.1f}) on {self.name} hits z={z_plane:.3f} too far away (t={t:.2f} m); "
                "check (u, v) or target z_plane"
            )
        pt = origin + t * direction
        pt[2] = float(z_plane)
        return pt

    def ray_to_depth(
        self,
        u: float,
        v: float,
        depth_m: float,
        *,
        normalized: bool = True,
        along_ray: bool = False,
    ) -> np.ndarray:
        """Return world 3D point along the ray at optical-axis Z `depth_m` (or Euclidean distance if `along_ray`)."""
        depth_m = float(depth_m)
        if depth_m <= 0.01:
            raise ValueError(f"depth_m must be > 0.01 m, got {depth_m}")
        col, row = self.norm_to_px(u, v) if normalized else (float(u), float(v))
        d_cam = self.undistort_ray_cam(col, row)
        if along_ray:
            p_cam = d_cam * depth_m
        else:
            if d_cam[2] <= 1e-4:
                raise ValueError(f"Pixel ({u}, {v}) on {self.name} is beyond 90 deg FOV; use along_ray=True")
            p_cam = d_cam * (depth_m / float(d_cam[2]))
        return self.T_world_cam[:3, :3] @ p_cam + self.T_world_cam[:3, 3]


# -- multi-view triangulation, epipolar lines & two-point grasp yaw ------------------------


def triangulate_rays(
    rays: Sequence[tuple[np.ndarray, np.ndarray]],
    cameras_and_uvs: Sequence[tuple[CameraModel, float, float]] | None = None,
    *,
    normalized: bool = True,
    min_angle_deg: float = 3.0,
) -> TriangulationResult:
    """Closed-form least-squares 3D intersection of N >= 2 world rays `[(origin, unit_dir), ...]`."""
    if len(rays) < 2:
        raise ValueError(f"triangulate_rays requires at least 2 rays, got {len(rays)}")

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    norm_rays: list[tuple[np.ndarray, np.ndarray]] = []
    for o_raw, d_raw in rays:
        o = np.asarray(o_raw, dtype=np.float64).reshape(3)
        d = np.asarray(d_raw, dtype=np.float64).reshape(3)
        d = d / float(np.linalg.norm(d))
        norm_rays.append((o, d))
        proj = np.eye(3) - np.outer(d, d)
        A += proj
        b += proj @ o

    # Maximum pairwise parallax angle between rays
    max_angle_deg = 0.0
    for i in range(len(norm_rays)):
        for j in range(i + 1, len(norm_rays)):
            cos_a = max(-1.0, min(1.0, abs(float(np.dot(norm_rays[i][1], norm_rays[j][1])))))
            ang = math.degrees(math.acos(cos_a))
            if ang > max_angle_deg:
                max_angle_deg = ang

    cond = float(np.linalg.cond(A))
    if cond > 1e8 or max_angle_deg < 0.25:
        raise ValueError(
            f"Degenerate ray triangulation (parallax={max_angle_deg:.2f} deg, cond={cond:.1e}); "
            "move wrist camera laterally before refining"
        )

    xyz = np.linalg.solve(A, b)

    # Check positive depth along every ray and perpendicular distance residual
    residuals: list[float] = []
    behind = False
    for o, d in norm_rays:
        t = float(np.dot(xyz - o, d))
        if t <= 0.01:
            behind = True
        closest = o + t * d
        residuals.append(float(np.linalg.norm(xyz - closest)))
    residual_m = float(np.mean(residuals))

    reproj_errs: list[float] = []
    if cameras_and_uvs:
        for cam, u, v in cameras_and_uvs:
            col_obs, row_obs = cam.norm_to_px(u, v) if normalized else (float(u), float(v))
            pr = cam.project(xyz)
            if math.isfinite(pr.col) and math.isfinite(pr.row):
                reproj_errs.append(math.hypot(pr.col - col_obs, pr.row - row_obs))
            else:
                reproj_errs.append(float("inf"))

    warnings: list[str] = []
    if behind:
        warnings.append("triangulated point lies behind at least one camera")
    if max_angle_deg < min_angle_deg:
        warnings.append(f"low parallax angle ({max_angle_deg:.1f} deg < {min_angle_deg:.1f} deg)")
    if residual_m > 0.03:
        warnings.append(f"large ray mismatch residual ({residual_m * 100:.1f} cm); verify matching points")

    valid = (not behind) and (max_angle_deg >= min_angle_deg) and (residual_m <= 0.06)
    return TriangulationResult(
        xyz=(round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)),
        residual_m=residual_m,
        ray_angle_deg=max_angle_deg,
        per_cam_reproj_px=tuple(reproj_errs),
        valid=valid,
        warning="; ".join(warnings) if warnings else None,
    )


def triangulate_observations(
    observations: Sequence[tuple[CameraModel, float, float]],
    *,
    normalized: bool = True,
    min_angle_deg: float = 3.0,
) -> TriangulationResult:
    """Triangulate a 3D point from 2+ `(CameraModel, u, v)` observations (supports pinhole + fisheye mix)."""
    rays = [cam.ray(u, v, normalized=normalized) for cam, u, v in observations]
    return triangulate_rays(rays, observations, normalized=normalized, min_angle_deg=min_angle_deg)


def epipolar_polyline(
    cam_src: CameraModel,
    u_src: float,
    v_src: float,
    cam_dst: CameraModel,
    *,
    z_min: float = 0.74,
    z_max: float = 1.20,
    n_samples: int = 25,
    normalized: bool = True,
) -> list[dict[str, float]]:
    """Sample 3D points along the source ray across `[z_min, z_max]` and project them into `cam_dst`.

    Works seamlessly across pinhole-to-pinhole AND pinhole-to-fisheye (e.g., head -> fisheye wrist)!
    Returns a list of in-bounds `{'z': z_m, 'u': u_dst, 'v': v_dst, 'col': col, 'row': row}`.
    """
    origin, direction = cam_src.ray(u_src, v_src, normalized=normalized)
    dz = float(direction[2])
    pts_3d: list[tuple[float, np.ndarray]] = []
    if abs(dz) >= 1e-3:
        for z_val in np.linspace(float(z_min), float(z_max), max(2, int(n_samples))):
            t = (float(z_val) - float(origin[2])) / dz
            if 0.05 < t < 3.5:
                pts_3d.append((float(z_val), origin + t * direction))
    else:
        for t in np.linspace(0.25, 2.0, max(2, int(n_samples))):
            p = origin + float(t) * direction
            pts_3d.append((float(p[2]), p))

    out: list[dict[str, float]] = []
    for z_val, pt in pts_3d:
        pr = cam_dst.project(pt)
        if pr.in_bounds:
            out.append(
                {
                    "z": round(z_val, 3),
                    "u": round(pr.u, 1),
                    "v": round(pr.v, 1),
                    "col": round(pr.col, 1),
                    "row": round(pr.row, 1),
                }
            )
    return out


def compute_grasp_yaw_deg(
    p1_world: Sequence[float],
    p2_world: Sequence[float],
    *,
    span_mode: str = "long_axis",
) -> tuple[float, float]:
    """Compute top-down gripper `grasp_yaw_deg` (PyRUA-Lean/MidRobo convention) and XY span (m).

    In PyRUA-Lean/MidRobo (`pitch=90, roll=0`), the jaw closing axis is `(-cos(yaw), -sin(yaw), 0)`.
    - `span_mode='long_axis'` (default): `p1 -> p2` is the object's long axis, so fingers close
      PERPENDICULAR to `(dx, dy)` across the narrow dimension -> `yaw = wrap_90(atan2(dx, -dy))`.
    - `span_mode='grasp_width'`: `p1 -> p2` are opposing finger contact points across the object,
      so fingers close ALONG `(dx, dy)` -> `yaw = wrap_90(atan2(dy, dx))`.
    """
    dx = float(p2_world[0]) - float(p1_world[0])
    dy = float(p2_world[1]) - float(p1_world[1])
    span_m = math.hypot(dx, dy)
    if span_m < 1e-4:
        return (0.0, 0.0)
    if span_mode == "long_axis":
        yaw = math.degrees(math.atan2(dx, -dy))
    elif span_mode == "grasp_width":
        yaw = math.degrees(math.atan2(dy, dx))
    else:
        raise ValueError(f"span_mode must be 'long_axis' or 'grasp_width', got {span_mode!r}")
    return (round(wrap_deg_90(yaw), 1), round(span_m, 4))


def make_anchor_dict(
    name: str,
    xyz: Sequence[float],
    *,
    z_plane: float | None = None,
    height_m: float = 0.04,
    grasp_yaw_deg: float = 0.0,
    span_m: float | None = None,
    camera: str = "cam_head",
    uv: tuple[float, float] | None = None,
    uv2: tuple[float, float] | None = None,
    source: str = "plane",
    residual_m: float | None = None,
    ray_angle_deg: float | None = None,
) -> dict[str, Any]:
    """Construct a MidRobo-compatible `scene[name]` dictionary from pure-RGB geometric anchoring."""
    x, y, z = round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)
    top_z = round(z + 0.5 * float(height_m), 4) if z_plane is None else round(max(z, float(z_plane) + 0.5 * float(height_m)), 4)
    span = round(float(span_m), 4) if span_m is not None else 0.05
    rec: dict[str, Any] = {
        "name": str(name),
        "xyz": (x, y, z),
        "top_z": top_z,
        "lwh_m": (span, min(span, 0.05), round(float(height_m), 4)),
        "grasp_yaw_deg": round(float(grasp_yaw_deg), 1),
        "camera": str(camera),
        "source": str(source),
    }
    if uv is not None:
        rec["uv"] = (round(float(uv[0]), 1), round(float(uv[1]), 1))
    if uv2 is not None:
        rec["uv2"] = (round(float(uv2[0]), 1), round(float(uv2[1]), 1))
    if residual_m is not None:
        rec["residual_m"] = round(float(residual_m), 4)
    if ray_angle_deg is not None:
        rec["ray_angle_deg"] = round(float(ray_angle_deg), 2)
    return rec


__all__ = [
    "CameraModel",
    "ProjectionResult",
    "TriangulationResult",
    "compute_grasp_yaw_deg",
    "epipolar_polyline",
    "make_anchor_dict",
    "triangulate_observations",
    "triangulate_rays",
    "wrap_deg_90",
    "wrap_deg_180",
]
