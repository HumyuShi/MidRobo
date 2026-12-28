"""Geometry, interpolation, and RGB plane projection primitives."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def canonicalize_angle(deg: float) -> float:
    wrapped = (float(deg) + 180.0) % 360.0 - 180.0
    if wrapped <= -180.0:
        wrapped += 360.0
    return wrapped


def canonicalize_rpy(rpy: Sequence[float]) -> tuple[float, float, float]:
    if len(rpy) != 3:
        raise ValueError(f"Expected 3-element RPY sequence, got {len(rpy)}")
    return (
        canonicalize_angle(rpy[0]),
        canonicalize_angle(rpy[1]),
        canonicalize_angle(rpy[2]),
    )


def _extract_xyz(ref: Sequence[float] | Mapping[str, Any]) -> Sequence[float]:
    if isinstance(ref, Mapping):
        for key in ("xyz", "xyz_m", "pos", "position"):
            val = ref.get(key)
            if val is not None:
                if len(val) != 3:
                    raise ValueError(f"Expected 3D coordinates under key {key!r}, got {len(val)}")
                return val
        raise ValueError(
            f"Reference mapping must contain one of 'xyz', 'xyz_m', 'pos', 'position'; got keys {sorted(ref.keys())}"
        )
    if len(ref) != 3:
        raise ValueError(f"Expected 3D reference point, got {len(ref)} values")
    return ref


def offset(
    ref: Sequence[float] | Mapping[str, Any] | None,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
) -> list[float]:
    if ref is None:
        return [round(float(dx), 6), round(float(dy), 6), round(float(dz), 6)]
    base = _extract_xyz(ref)
    return [
        round(float(base[0]) + float(dx), 6),
        round(float(base[1]) + float(dy), 6),
        round(float(base[2]) + float(dz), 6),
    ]


def lerp(p0: Sequence[float], p1: Sequence[float], t: float) -> list[float]:
    a = np.asarray(p0, dtype=float)
    b = np.asarray(p1, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in lerp: {a.shape} vs {b.shape}")
    out = a + (b - a) * float(t)
    return [round(float(v), 6) for v in out.tolist()]


def lerp_rpy(
    rpy0: Sequence[float],
    rpy1: Sequence[float],
    t: float,
) -> tuple[float, float, float]:
    a0 = canonicalize_rpy(rpy0)
    a1 = canonicalize_rpy(rpy1)
    tf = float(t)
    res: list[float] = []
    for u, v in zip(a0, a1):
        delta = canonicalize_angle(v - u)
        res.append(round(canonicalize_angle(u + delta * tf), 6))
    return (res[0], res[1], res[2])


def bezier(*args: Any, **kwargs: Any) -> list[float]:
    """Evaluate a Bezier curve via ``bezier(start, via, end, t)`` or ``bezier(pts, t)``."""
    if kwargs:
        if "pts" in kwargs:
            pts = kwargs["pts"]
            t = kwargs["t"] if "t" in kwargs else args[0]
        elif {"start", "via", "end", "t"} <= set(kwargs):
            pts = [kwargs["start"], kwargs["via"], kwargs["end"]]
            t = kwargs["t"]
        elif len(args) == 3 and "t" in kwargs:
            pts = list(args)
            t = kwargs["t"]
        elif len(args) == 1 and "t" in kwargs:
            pts = args[0]
            t = kwargs["t"]
        else:
            raise TypeError(f"Unsupported keyword arguments for bezier(): {sorted(kwargs.keys())}")
    elif len(args) == 2:
        pts, t = args
    elif len(args) >= 3:
        pts = list(args[:-1])
        t = args[-1]
    else:
        raise TypeError(
            f"bezier() expects (start, via, end, t) or (pts, t), got {len(args)} positional args"
        )

    if not pts:
        raise ValueError("bezier() requires at least one control point")
    tf = float(t)
    work = np.asarray(pts, dtype=float).copy()
    if work.ndim != 2:
        raise ValueError(f"Expected 2D array of control points, got shape {work.shape}")
    for _ in range(len(work) - 1):
        work = (1.0 - tf) * work[:-1] + tf * work[1:]
    return [round(float(v), 6) for v in work[0].tolist()]


def triangulate(
    ray_a: tuple[Sequence[float], Sequence[float]],
    ray_b: tuple[Sequence[float], Sequence[float]],
) -> list[float]:
    o1 = np.asarray(ray_a[0], dtype=float)
    d1 = np.asarray(ray_a[1], dtype=float)
    o2 = np.asarray(ray_b[0], dtype=float)
    d2 = np.asarray(ray_b[1], dtype=float)

    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-12 or n2 < 1e-12:
        raise ValueError("Ray direction vectors must be non-zero")
    u = d1 / n1
    v = d2 / n2
    w0 = o1 - o2

    b = float(np.dot(u, v))
    d = float(np.dot(u, w0))
    e = float(np.dot(v, w0))
    denom = 1.0 - b * b

    if abs(denom) < 1e-9:
        s = -d
        p1 = o1 + s * u
        p2 = o2
    else:
        s = (b * e - d) / denom
        t = (e - b * d) / denom
        p1 = o1 + s * u
        p2 = o2 + t * v

    mid = 0.5 * (p1 + p2)
    return [round(float(val), 6) for val in mid.tolist()]


def pixel_to_plane_anchor(
    u: float,
    v: float,
    *,
    z: float | None = None,
    height: float | None = None,
    table_z: float = 0.72,
    image_size: tuple[int, int] = (1000, 1000),
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] = (
        (-0.45, 0.45),
        (-0.28, 0.28),
    ),
) -> list[float]:
    w, h = image_size
    nx = float(u) / float(w)
    ny = float(v) / float(h)
    (xmin, xmax), (ymin, ymax) = workspace_xy
    x = xmin + nx * (xmax - xmin)
    y = ymax - ny * (ymax - ymin)
    if z is not None:
        z_out = float(z)
    elif height is not None:
        z_out = float(table_z) + float(height)
    else:
        z_out = float(table_z)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z_out)):
        raise ValueError("Non-finite anchor coordinates")
    return [round(x, 4), round(y, 4), round(z_out, 4)]
