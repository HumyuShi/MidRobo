"""End-to-end smoke test for LiberoPyruaRawRgbEnv (100% Raw-RGB zero-overlay calibrated anchor-RUA on LIBERO + LIBERO-90)."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

PEAR_ROOT = Path(__file__).resolve().parents[3]
if str(PEAR_ROOT) not in sys.path:
    sys.path.insert(0, str(PEAR_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Pure-RGB LIBERO + LIBERO-90 smoke test")
    ap.add_argument(
        "--allow-skip-sim",
        action="store_true",
        help="Exit 0 if mujoco/robosuite are absent in the active Python environment.",
    )
    args = ap.parse_args()

    from pear.envs.libero_pyrua_raw_rgb.env import DEFAULT_PYRUA_RGB_ROOT, LiberoPyruaRawRgbEnv

    # 1. Verify parser recognizes pure-RGB anchor/refine/move code (when verl is present)
    try:
        from pear.agent_loop.python_tool_parser import Qwen3_8PyruaToolParser
    except ImportError as exc:
        print(f"[SKIP PARSER] Current Python lacks verl ({exc}); proceeding to live LIBERO.")
    else:
        sample = (
            "<think>Target mug is near u=480, v=560 on the raw head RGB image.</think>\n"
            "```python\n"
            "mug = anchor('mug', 480, 560, height=0.06)\n"
            "robot.open('R')\n"
            "r = robot.move('R', offset(mug, 0, 0, 0.12), rpy=(0.0, 90.0, mug['grasp_yaw_deg']))\n"
            "print(r.ok)\n"
            "```"
        )
        _, code = Qwen3_8PyruaToolParser.extract_code(sample)
        assert "anchor('mug', 480, 560" in code
        print("[PASS PARSER] Qwen3_8PyruaToolParser extracted raw-RGB anchor/move code.")

    # 2. Verify live LIBERO + LIBERO-90 episodes & strict 100% raw pixel equality
    # Enter process_context() BEFORE importing mujoco/robosuite so Mesa EGL vars are set first.
    mesa_dir = os.environ.get("LIBERO_MESA_DIR", "")
    pyrua_root = os.environ.get("PYRUA_RGB_ROOT", DEFAULT_PYRUA_RGB_ROOT)
    out_dir = Path(tempfile.mkdtemp(prefix="midrobo_raw_rgb_smoke_"))

    try:
        ctx = LiberoPyruaRawRgbEnv.process_context([pyrua_root, mesa_dir])
        ctx.__enter__()
    except ImportError as exc:
        if args.allow_skip_sim:
            print(f"[SKIP LIVE LIBERO] Current Python lacks simulator deps ({exc}); parser & imports OK.")
            return
        print(
            f"[FAIL LIVE LIBERO] Missing simulator dependencies ({exc}). "
            "Run inside PEAR's libero environment or pass --allow-skip-sim.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    try:
        for suite, task_id, trial_id in [("libero_object", 0, 40), ("libero_90", 0, 0)]:
            env = LiberoPyruaRawRgbEnv(suite=suite, task_id=task_id, trial_id=trial_id)
            try:
                obs0 = env.open()
                assert len(obs0["images"]) == 2
                assert obs0["images"][0].size == (640, 480)
                assert obs0["images"][1].size == (640, 480)
                # Strict pixel-equality check: env output MUST equal raw camera RGB (zero overlay)
                raw_head = np.ascontiguousarray(env.scene.view("cam_head")["color"], dtype=np.uint8)
                raw_wrist = np.ascontiguousarray(env.scene.view("cam_right_wrist")["color"], dtype=np.uint8)
                assert np.array_equal(np.asarray(obs0["images"][0]), raw_head), "Head frame has unexpected overlay!"
                assert np.array_equal(np.asarray(obs0["images"][1]), raw_wrist), "Wrist frame has unexpected overlay!"

                r1 = env.step(
                    {
                        "code": (
                            "t = anchor('target', 500, 520, height=0.05, u2=540, v2=520)\n"
                            "p = project('target', 'cam_head')\n"
                            "mv = robot.move('R', offset(t, 0, 0, 0.16), rpy=(0.0, 90.0, t['grasp_yaw_deg']), mode='plan')\n"
                            "print('ANCHOR', t['xyz'], t['grasp_yaw_deg'], 'PROJ', p['u'], p['v'], 'MV', mv.ok)"
                        )
                    }
                )
                assert r1["outcome"] in ("ok", "done"), f"{suite} step1 unexpected: {r1}"
                assert "ANCHOR" in r1["obs_text"], f"{suite} missing ANCHOR: {r1['obs_text']}"
                if r1["images"]:
                    raw_head_1 = np.ascontiguousarray(env.scene.view("cam_head")["color"], dtype=np.uint8)
                    assert np.array_equal(np.asarray(r1["images"][0]), raw_head_1), "Turn1 head frame has overlay!"
                    r1["images"][0].save(out_dir / f"{suite}_turn1_head.png")
                    r1["images"][1].save(out_dir / f"{suite}_turn1_wrist.png")

                r2 = env.step(
                    {
                        "code": (
                            "t2 = refine('target', 500, 500, cam='cam_right_wrist')\n"
                            "print('REFINE', t2['xyz'], t2['source'], "
                            "round(float(t2.get('residual_m') or 0.0), 4), "
                            "round(float(t2.get('ray_angle_deg') or 0.0), 1))"
                        )
                    }
                )
                assert r2["outcome"] in ("ok", "done"), f"{suite} step2 unexpected: {r2}"
                assert "REFINE" in r2["obs_text"], f"{suite} missing REFINE: {r2['obs_text']}"
                obs0["images"][0].save(out_dir / f"{suite}_turn0_head.png")
                obs0["images"][1].save(out_dir / f"{suite}_turn0_wrist.png")
                print(
                    f"[PASS LIVE {suite}] zero_overlay=True | saved={out_dir} | turn1={r1['obs_text'][:120]!r}"
                )
            finally:
                env.close()
    finally:
        ctx.__exit__(None, None, None)


if __name__ == "__main__":
    main()
