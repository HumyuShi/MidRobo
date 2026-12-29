"""Pure-RGB multi-view 3-D perception (``depth=false``) for one-arm benchmarks (e.g. LIBERO).

Reuses Fast-RUA's canonical pure-RGB visual-hull engine (:mod:`.hull`) and epipolar/colour
cross-view matcher (:mod:`.matching`) on top of SAM3 outlines and camera pinhole models, without
ever reading any depth map.  Used when ``ArmSession`` runs with ``depth=false``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..errors import Refused
from ..robot.results import Mask, MaskList, Spot, Thing
from . import hull
from .hull import Sight
from .matching import (MAX_PICTURE_SHARE, MIN_PIXELS, Matcher, colour_gap, colour_of, iou, parts)
from .rgbd import (CANDIDATE_MIN_SCORE, HAND, MOVED, ON_ROBOT, OTHER_MAX, OTHER_SCORE, ROBOT_SCORE,
                   SAME_OUTLINE_IOU, TEXT_MAX, TEXT_MIN_SCORE, DepthScene, DepthView, _describe,
                   _frame_ids, _pixel, _Record, spot)

#: Default LIBERO arm-frame table plane (z = 0.0) and workspace extent ((x0, x1), (y0, y1)).
LIBERO_TABLE_Z = 0.0
LIBERO_TABLE_XY = ((0.0, 1.15), (-0.70, 0.70))
#: Minimum hull agreement to merge text masks across cameras without extra clicks.
CROSS_FIT_MIN = 0.55
CROSS_COLOUR_MAX = 40.0


@dataclass
class _RgbView:
    """Thin pure-RGB adapter around :class:`DepthView` exposing only image, camera, robot mask,
    and Lab colour (never depth) for :class:`Matcher` and :mod:`hull`."""

    cam: str
    camera: object
    image: np.ndarray
    robot: np.ndarray
    step: int
    frame_id: str | None = None
    _lab: np.ndarray | None = None

    @property
    def blind(self) -> np.ndarray:
        return self.robot

    @property
    def lab(self) -> np.ndarray:
        if self._lab is None:
            self._lab = cv2.cvtColor(self.image, cv2.COLOR_RGB2LAB)
        return self._lab


def _wrap(view: DepthView) -> _RgbView:
    return _RgbView(cam=view.cam, camera=view.camera, image=view.image, robot=view.robot,
                    step=view.step, frame_id=view.frame_id)


def _hull_center(shape: hull.Shape) -> np.ndarray | None:
    if not shape.ok or shape.center is None:
        return None
    return np.asarray(shape.center, float)


class RgbArmScene(DepthScene):
    """SAM3 + multi-view pure-RGB visual-hull perception (strictly no depth)."""

    def __init__(self, url: str, *, cams: list[str], check_cam, log=None, client=None,
                 table_z: float = LIBERO_TABLE_Z, table_xy: tuple = LIBERO_TABLE_XY, **kwargs):
        super().__init__(url, cams=cams, check_cam=check_cam, log=log, client=client, **kwargs)
        self.table_z = float(table_z)
        self.table_xy = table_xy
        # Remember per-Thing pure-RGB sights/heights for re-measurement and surface_along.
        self._shapes: dict[int, hull.Shape] = {}
        self._sights: dict[int, list[Sight]] = {}

    def _sight(self, rv: _RgbView, mask: np.ndarray) -> Sight:
        return Sight(rv.cam, rv.camera, np.asarray(mask, bool), rv.robot, table=self.table_xy)

    def _rgb_views(self, allowed: list[str]) -> dict[str, _RgbView]:
        raw = self.views(allowed)
        return {c: _wrap(raw[c]) for c in allowed if c in raw}

    def _segment_rgb(self, rv: _RgbView, **prompt) -> list:
        # DepthScene.segment only touches view.image and view.cam (never view.depth).
        return self.segment(rv, **prompt)

    def _valid_masks(self, rv: _RgbView, segments) -> list[tuple[np.ndarray, float]]:
        kept: list[tuple[np.ndarray, float]] = []
        for seg in sorted(segments, key=lambda s: -s.score):
            if seg.score < TEXT_MIN_SCORE:
                continue
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size:
                continue
            if any(iou(m, km) > SAME_OUTLINE_IOU for km, _ in kept):
                continue
            if np.count_nonzero(m & rv.robot) >= ON_ROBOT * area and seg.score < ROBOT_SCORE:
                continue
            kept.append((m, float(seg.score)))
        return kept[:TEXT_MAX]

    def _match_other_views(self, primary_rv: _RgbView, primary_mask: np.ndarray,
                           rviews: dict[str, _RgbView], *, text: str | None = None,
                           text_answers: dict[str, list] | None = None,
                           clicks: tuple = ()) -> list[tuple[_RgbView, np.ndarray, float, dict]]:
        """Find matching outlines of the same object in all other allowed cameras using pure-RGB
        epipolar/cone geometry + Lab colour (via :class:`Matcher`)."""
        first_sight = self._sight(primary_rv, primary_mask)
        first_col = colour_of(primary_rv.lab, primary_mask, primary_rv.robot)
        matcher = Matcher(self._segment_rgb, first_sight, first_col, text=text,
                          floor=self.table_z, text_min_score=CANDIDATE_MIN_SCORE)
        others = [rv for cam, rv in rviews.items() if cam != primary_rv.cam]
        matched: list[tuple[_RgbView, np.ndarray, float, dict]] = []
        for ov in others:
            tf = text_answers.get(ov.cam) if text_answers is not None else None
            cand = matcher.find_in(ov, text_found=tf, clicks=clicks)
            if cand is not None:
                matched.append((ov, cand.mask, cand.score, {"matched": cand.how}))
        return matched

    def _build_thing(self, pairs: list[tuple[_RgbView, np.ndarray, float, Mask]], label: str, *,
                     text: str | None = None, notes: list[str] | None = None,
                     keep_id: int | None = None, prior_height: float | None = None) -> Thing:
        notes = list(notes or [])
        sights = [self._sight(rv, m) for rv, m, _, _ in pairs]
        masks = {rv.cam: mk for rv, _, _, mk in pairs}
        step = max(rv.step for rv, _, _, _ in pairs)
        if len(sights) >= 2:
            sh = hull.shape(sights, floor=self.table_z)
            if not sh.ok:
                # Fallback to primary single-view reconstruction if two masks disagree cleanly.
                sh = hull.single(sights[0], floor=self.table_z, height=prior_height)
                notes.append("the two camera outlines did not agree in 3-D; fell back to 1-view estimate")
        else:
            sh = hull.single(sights[0], floor=self.table_z, height=prior_height)
        if not sh.ok or sh.center is None or sh.size is None:
            why = "; ".join(sh.notes) if sh.notes else "could not reconstruct 3-D position from RGB outlines"
            return Thing(id=0, label=label, found=False, masks=masks, frame_ids=_frame_ids(masks),
                         why_missing=why, notes=notes)

        length, width, height = float(sh.size[0]), float(sh.size[1]), float(sh.size[2])
        is_round = bool(sh.round)
        if is_round or sh.yaw is None:
            grip_yaw = None
        else:
            rad = math.radians(float(sh.yaw))
            minor = np.array([-math.sin(rad), math.cos(rad)])
            grip_yaw = self.closing_yaw(minor)

        warning = None
        if sh.single:
            warning = (f"1 view ({sights[0].cam} only, no depth camera): height is guessed "
                       f"(~{100 * height:.1f} cm, ±{sh.err_mm:.0f} mm); hover the wrist camera 25-35 cm "
                       "above it pointing down and call robot.measure(thing) again for 2-view accuracy")
        else:
            min_exp = min(sh.explained.values()) if sh.explained else 1.0
            if min_exp < 0.75:
                warning = ("the two cameras agree only roughly on this outline: check with "
                           "robot.look('all', masks=[thing], tile=True)")
        for n in sh.notes:
            if n not in notes:
                notes.append(n)

        thing_id = keep_id or self.next_thing
        if keep_id is None:
            self.next_thing += 1
        lo_z = float(sh.bottom if sh.bottom is not None else self.table_z)
        hi_z = float(sh.top if sh.top is not None else lo_z + height)
        center = tuple(round(float(v), 4) for v in sh.center)
        thing = Thing(
            id=thing_id, label=label, found=True, center_xyz=center,
            top=round(hi_z, 4), size=(round(length, 4), round(width, 4), round(height, 4)),
            grip_yaw=grip_yaw, on=f"z {lo_z:.3f}", on_z=round(lo_z, 4),
            views=sorted(masks), warning=warning, masks=masks, seq=step,
            round=is_round, notes=notes, step=step, frame_ids=_frame_ids(masks),
        )
        pts = sh.surface if (sh.surface is not None and len(sh.surface)) else np.array([sh.center], float)
        self.records[thing.id] = _Record(thing, pts, text)
        self._shapes[thing.id] = sh
        self._sights[thing.id] = sights
        return thing

    # -- measure overrides (strictly depth-free) -------------------------------------------------
    def measure(self, target, *, cams="auto") -> Thing:
        allowed = self._cams(cams)
        t0 = time.monotonic()
        prior = None
        prior_h = None
        if isinstance(target, Thing):
            prior = self.records.get(target.id)
            if prior is not None and prior.thing.size is not None:
                prior_h = float(prior.thing.size[2])
            near = np.asarray(target.center_xyz, float) if target.center_xyz is not None else None
            if prior is not None and (prior.moved is not None or target.id in self.carried):
                near = self._place(target.id, prior)
            keep = target.id if prior else None
            text = prior.text if prior else (None if target.label.startswith("at (") else target.label)
            if text:
                thing = self._rgb_by_words(text, allowed, near=near, keep_id=keep, prior_height=prior_h)
                if not thing.found and near is not None:
                    thing = self._rgb_by_place(near, allowed, target.label, keep_id=keep,
                                               text=text, prior_height=prior_h)
            elif near is not None:
                thing = self._rgb_by_place(near, allowed, target.label, keep_id=keep, prior_height=prior_h)
            else:
                raise Refused("measure: that Thing was not found; measure words, a Mask or a pixel instead")
        elif isinstance(target, str):
            thing = self._rgb_by_words(target, allowed)
        elif isinstance(target, Mask):
            mask, view = self.known(target)
            rv = _wrap(view)
            rviews = self._rgb_views(allowed)
            rviews[rv.cam] = rv
            matched = self._match_other_views(rv, mask.pixels, rviews, text=mask.prompt.get("text"))
            pairs = [(rv, mask.pixels, mask.score, mask)]
            for ov, om, osc, oprompt in matched:
                omk = self.register(ov, om, mask.label, osc, oprompt)
                pairs.append((ov, om, osc, omk))
            thing = self._build_thing(pairs, mask.label, text=mask.prompt.get("text"))
        elif isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
            thing = self._rgb_by_pixel(self.check_cam(target[0]), target[1], allowed)
        elif isinstance(target, (tuple, list)) and target and all(isinstance(m, Mask) for m in target):
            known = [self.known(m) for m in target]
            if len({m.cam for m, _ in known}) != len(known):
                raise Refused("measure: give at most one Mask per camera (all of the same object)")
            pairs = [(_wrap(v), m.pixels, m.score, m) for m, v in known]
            thing = self._build_thing(pairs, known[0][0].label, text=known[0][0].prompt.get("text"))
        else:
            raise Refused("measure: target is words ('red mug'), a Mask, (cam, (x, y)), a list of Masks of one "
                          "object in different cameras, or a Thing measured before")

        if prior is not None and thing.found and prior.thing.center_xyz is not None:
            moved = float(np.linalg.norm(np.asarray(thing.center_xyz) - np.asarray(prior.thing.center_xyz)))
            if moved > MOVED:
                thing.notes.insert(0, f"moved {100 * moved:.1f} cm since it was measured")
        hand = self.hands.get(self.by_hand.get(thing.id, HAND))
        if thing.found and thing.id in self.carried and hand is not None:
            self.carried[thing.id] = np.asarray(hand(), float).copy()
        self.log({"kind": "measure", "mode": "rgb_hull", "target": _describe(target), "id": thing.id,
                  "found": thing.found, "views": thing.views, "center": thing.center_xyz, "size": thing.size,
                  "s": round(time.monotonic() - t0, 3)})
        return thing

    def _rgb_by_words(self, text: str, allowed: list[str], *, near: np.ndarray | None = None,
                      keep_id: int | None = None, prior_height: float | None = None) -> Thing:
        text = (text or "").strip()
        if not text:
            raise Refused("measure: the words name the object, e.g. 'red mug'")
        rviews = self._rgb_views(allowed)
        present = [rviews[c] for c in allowed if c in rviews]
        if not present:
            raise Refused("no pictures from those cameras now")
        jobs = {rv.cam: self._pool.submit(self._segment_rgb, rv, text=text,
                                          min_score=CANDIDATE_MIN_SCORE, max_masks=TEXT_MAX)
                for rv in present}
        answers = {cam: job.result() for cam, job in jobs.items()}
        # Prefer agentview as primary when present, else first view with detections.
        cands: list[tuple[_RgbView, np.ndarray, float, np.ndarray]] = []
        for rv in present:
            for m, sc in self._valid_masks(rv, answers[rv.cam]):
                sh1 = hull.single(self._sight(rv, m), floor=self.table_z, height=prior_height)
                ctr = _hull_center(sh1)
                if ctr is not None:
                    cands.append((rv, m, sc, ctr))
        if not cands:
            return Thing(id=0, label=text, found=False,
                         why_missing=f"no '{text}' outlined in {', '.join(rv.cam for rv in present)}",
                         notes=["the words find by appearance: name how it looks (colour, shape, what it is), or "
                                "point at it: robot.measure((cam, (x, y)))"])
        if near is not None:
            pick = min(cands, key=lambda c: float(np.linalg.norm(c[3] - near)))
        else:
            # Prefer highest SAM3 score (tie-break: agentview first for full workspace context).
            pick = max(cands, key=lambda c: (c[2], 1 if c[0].cam == "agentview" else 0))

        prv, pm, psc, _ = pick
        pmk = self.register(prv, pm, text, psc, {"text": text})
        clicks = (near,) if near is not None else ()
        matched = self._match_other_views(prv, pm, rviews, text=text, text_answers=answers, clicks=clicks)
        pairs = [(prv, pm, psc, pmk)]
        for ov, om, osc, oprompt in matched:
            omk = self.register(ov, om, text, osc, oprompt)
            pairs.append((ov, om, osc, omk))

        # Report other distinct instances in the primary camera.
        others = [c for c in cands if c[0].cam == prv.cam and iou(c[1], pm) < SAME_OUTLINE_IOU
                  and c[2] >= OTHER_SCORE]
        notes = []
        if others:
            listed = "; ".join(f"at ({c[3][0]:.2f}, {c[3][1]:.2f}, {c[3][2]:.2f}) score {c[2]:.2f}"
                               for c in others[:OTHER_MAX])
            more = f" and {len(others) - OTHER_MAX} more" if len(others) > OTHER_MAX else ""
            notes.append(f"other '{text}' seen: {listed}{more}")
        return self._build_thing(pairs, text, text=text, notes=notes, keep_id=keep_id,
                                 prior_height=prior_height)

    def _rgb_by_pixel(self, cam: str, xy, allowed: list[str]) -> Thing:
        rviews = self._rgb_views(allowed)
        if cam not in rviews:
            rviews[cam] = _wrap(self.view(cam))
        rv = rviews[cam]
        x, y = _pixel(xy, "measure((cam, (x, y))): (x, y) is a pixel")
        xi, yi = int(round(x)), int(round(y))
        best = None
        for seg in self._segment_rgb(rv, points=[(x, y)]):
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            h, w = m.shape
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size or not (0 <= yi < h and 0 <= xi < w) \
                    or not seg.mask[yi, xi]:
                continue
            if best is None or seg.score > best[1]:
                best = (m, float(seg.score))
        label = f"at ({x:.0f}, {y:.0f})"
        if best is None:
            return Thing(id=0, label=label, found=False,
                         why_missing=f"SAM3 outlines no object at ({x:.0f}, {y:.0f}) in {cam}")
        pmk = self.register(rv, best[0], label, best[1], {"points": [(x, y)], "labels": [1]})
        matched = self._match_other_views(rv, best[0], rviews)
        pairs = [(rv, best[0], best[1], pmk)]
        for ov, om, osc, oprompt in matched:
            omk = self.register(ov, om, label, osc, oprompt)
            pairs.append((ov, om, osc, omk))
        return self._build_thing(pairs, label)

    def _rgb_by_place(self, center: np.ndarray, allowed: list[str], label: str, *,
                      keep_id: int | None, text: str | None = None,
                      prior_height: float | None = None) -> Thing:
        rviews = self._rgb_views(allowed)
        pairs = []
        for cam in allowed:
            rv = rviews.get(cam)
            if rv is None:
                continue
            px = rv.camera.pixel(center)
            if px is None:
                continue
            xi, yi = int(round(px[0])), int(round(px[1]))
            h, w = rv.image.shape[:2]
            if not (0 <= xi < w and 0 <= yi < h) or rv.robot[yi, xi]:
                continue
            best = None
            for seg in self._segment_rgb(rv, points=[(float(px[0]), float(px[1]))]):
                m = parts(seg.mask)
                area = int(np.count_nonzero(m))
                if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size or not seg.mask[yi, xi]:
                    continue
                if best is None or seg.score > best[1]:
                    best = (m, float(seg.score))
            if best is not None:
                mk = self.register(rv, best[0], label, best[1],
                                   {"points": [(round(px[0], 1), round(px[1], 1))], "labels": [1]})
                pairs.append((rv, best[0], best[1], mk))
        if not pairs:
            return Thing(id=0, label=label, found=False,
                         why_missing="nothing is outlined where it was (it may have moved): measure by words or pixel")
        return self._build_thing(pairs, label, text=text, keep_id=keep_id, prior_height=prior_height)

    # -- pure-RGB to_world without z= or pair= ---------------------------------------------------
    def to_world_rgb(self, cam: str, xy) -> Spot:
        """Pure-RGB fallback for ``to_world(cam, xy)`` when neither ``z=`` nor ``pair=`` is given:
        checks if the pixel hits a measured Thing (uses hull surface_along / top plane), else
        intersects the ray with the table plane ``z = self.table_z`` (never reads depth)."""
        cam = self.check_cam(cam)
        views = self.views([cam])
        view = views[cam]
        x, y = _pixel(xy, "to_world: xy is a pixel (x, y)")
        h, w = view.image.shape[:2]
        xi, yi = min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1)
        # 1. Check most recently measured Things that have a mask in this camera.
        for tid in sorted(self.records, reverse=True):
            rec = self.records[tid]
            mk = rec.thing.masks.get(cam)
            if mk is None or not mk.pixels[yi, xi]:
                continue
            sights = self._sights.get(tid)
            sh = self._shapes.get(tid)
            if sights and len(sights) >= 2:
                idx = next((i for i, s in enumerate(sights) if s.cam == cam), None)
                if idx is not None:
                    pt, ok = hull.surface_along(sights, idx, (x, y), floor=self.table_z,
                                                top=sh.top if sh else None)
                    if pt is not None:
                        d = float(np.linalg.norm(pt - view.camera.position))
                        return Spot(
                            xyz=tuple(round(float(v), 4) for v in pt), cam=cam, px=(x, y),
                            source=f"measured {rec.thing.label} (pure-RGB 2-view)",
                            warning=None if ok else "approximate pure-RGB point (not confirmed by second camera)",
                            mm_per_px=round(1000.0 * d / min(view.camera.fx, view.camera.fy), 1),
                        )
            if rec.thing.top is not None:
                sp = spot(views, cam, (x, y), z=rec.thing.top, check_cam=self.check_cam)
                sp.source = f"measured {rec.thing.label} top z={rec.thing.top:.3f} (pure-RGB)"
                return sp
        # 2. Fall back to table plane intersection (pure-RGB, no depth).
        sp = spot(views, cam, (x, y), z=self.table_z, check_cam=self.check_cam)
        note = (f"pure-RGB mode (no depth camera): projected onto table plane z={self.table_z:.3f}; "
                "pass z= or pair=(cam2, xy2) for a point above the table")
        sp.source = f"table plane z {self.table_z:.3f} (pure-RGB)"
        sp.warning = note if sp.warning is None else f"{note}; {sp.warning}"
        if view.robot[yi, xi]:
            sp.warning = f"that pixel shows the robot; {sp.warning}"
        return sp
