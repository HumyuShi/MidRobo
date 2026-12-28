"""Unit tests for the MidRobo SDK."""

from __future__ import annotations

import contextlib
import io
import json
import time
import unittest
from pathlib import Path

from midrobo import (
    ActionReceipt,
    EmbodimentSpec,
    EpisodeRunner,
    MockRobotAdapter,
    RobotAdapter,
    bezier,
    build_namespace,
    build_system_prompt,
    build_tool_message,
    build_user_message,
    canonicalize_rpy,
    exec_code,
    exec_code_captured,
    extract_code,
    lerp,
    lerp_rpy,
    offset,
    triangulate,
    trim_image_history,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "examples" / "data"


class TestMidRoboSDK(unittest.TestCase):
    def test_primitives_v4_and_extensions(self) -> None:
        self.assertEqual(canonicalize_rpy((190.0, -180.0, 360.0)), (-170.0, 180.0, 0.0))

        self.assertEqual(offset(None, 0.1, 0.2, 0.8), [0.1, 0.2, 0.8])
        self.assertEqual(offset([0.1, 0.2, 0.8], dz=0.05), [0.1, 0.2, 0.85])
        self.assertEqual(
            offset({"xyz": [0.1, 0.2, 0.8], "top_z": 0.84}, dx=-0.02, dz=0.04),
            [0.08, 0.2, 0.84],
        )
        self.assertEqual(offset({"xyz_m": [0.0, 0.0, 0.72]}, dy=0.1), [0.0, 0.1, 0.72])

        self.assertEqual(lerp([0.0, 0.0, 0.0], [1.0, 2.0, 4.0], 0.5), [0.5, 1.0, 2.0])
        self.assertEqual(lerp_rpy((170.0, 0.0, 0.0), (-170.0, 0.0, 0.0), 0.5), (180.0, 0.0, 0.0))

        q4 = bezier([0.0, 0.0, 0.8], [0.5, 1.0, 1.0], [1.0, 0.0, 0.8], 0.5)
        q2 = bezier([[0.0, 0.0, 0.8], [0.5, 1.0, 1.0], [1.0, 0.0, 0.8]], 0.5)
        self.assertEqual(q4, [0.5, 0.5, 0.9])
        self.assertEqual(q4, q2)
        self.assertEqual(
            bezier(start=[0.0, 0.0], via=[0.5, 1.0], end=[1.0, 0.0], t=0.5),
            [0.5, 0.5],
        )

        pt = triangulate(([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), ([0.5, 1.0, 0.0], [0.0, -1.0, 0.0]))
        self.assertEqual(pt, [0.5, 0.0, 0.0])

    def test_canonical_v4_protocol_formatting(self) -> None:
        sys_off = build_system_prompt(thinking=False)
        self.assertIn("Unified MidRobo Python API v4", sys_off)
        self.assertIn("[Thinking: off]", sys_off)
        self.assertNotIn("[EmbodimentSpec]", sys_off)

        sys_on = build_system_prompt(thinking=True)
        self.assertIn("[Thinking: on]", sys_on)
        self.assertIn("`<think>...</think>`", sys_on)
        self.assertIn("`<think>`", sys_on)

        spec = EmbodimentSpec(robot_id="dual_arm_tabletop", arms=("L", "R"))
        block = spec.format_block()
        self.assertTrue(block.startswith("[EmbodimentSpec]\n"))
        self.assertNotIn("[/EmbodimentSpec]", block)
        for key in (
            "robot_id:",
            "arms:",
            "dof_per_arm:",
            "mobile_base:",
            "arm_base_sep_m:",
            "max_reach_m:",
            "gripper_max_width_m:",
            "table_z_min_m:",
            "top_grasp_quat_wxyz:",
            "tcp_align_quat_wxyz:",
            "control_frame:",
            "cameras_available:",
            "perception_mode:",
        ):
            self.assertIn(key, block)

        robot = MockRobotAdapter(arms=("L", "R"))
        usr = build_user_message(
            "Pick up the blue plush toy.",
            embodiment=spec,
            cameras=("head", "left_wrist"),
            state=robot.state(),
        )
        self.assertIn("[EmbodimentSpec]", usr)
        self.assertIn("[cam:head]<image>[cam:left_wrist]<image>\nPick up the blue plush toy.", usr)
        self.assertIn('"arm_initial":', usr)
        self.assertIn('"xyz_m":', usr)
        self.assertIn('"rpy_deg":', usr)

        tool_msg = build_tool_message(arms_state=robot.state(), ok=True, cameras=("head",))
        self.assertEqual(tool_msg["role"], "tool")
        self.assertTrue(tool_msg["content"].startswith("[cam:head]<image>\n{"))
        parsed_tool = json.loads(tool_msg["content"].split("<image>\n", 1)[1])
        self.assertTrue(parsed_tool["ok"])
        self.assertIn("arms", parsed_tool)

        raw_parsed = extract_code("robot.open('L')\ndone()")
        self.assertEqual(raw_parsed.thinking, "")
        self.assertEqual(raw_parsed.code, "robot.open('L')\ndone()")

        fenced_parsed = extract_code("<think>Plan move</think>\n```python\nrobot.open('L')\ndone()\n```")
        self.assertEqual(fenced_parsed.thinking, "Plan move")
        self.assertIn("robot.open('L')", fenced_parsed.code)

    def test_safety_guard_and_captured_execution(self) -> None:
        robot = MockRobotAdapter()
        ns = build_namespace(robot)
        with self.assertRaises(ValueError):
            exec_code("import os\nos.system('echo nope')", ns)
        with self.assertRaises(ValueError):
            exec_code("open('/etc/passwd')", ns)

        res_ok = exec_code_captured("print('hello')\nx = offset(None, 0.1, 0.0, 0.9)\nx[2]", ns)
        self.assertTrue(res_ok.ok)
        self.assertEqual(res_ok.stdout.strip(), "hello")
        self.assertEqual(res_ok.last_expr, 0.9)

        res_err = exec_code_captured("1 / 0", ns)
        self.assertFalse(res_err.ok)
        self.assertEqual(res_err.error_type, "ZeroDivisionError")
        self.assertIn("ZeroDivisionError", res_err.traceback or "")

        t0 = time.monotonic()
        res_timeout = exec_code_captured("while True:\n    pass", ns, timeout_s=0.15)
        self.assertFalse(res_timeout.ok)
        self.assertEqual(res_timeout.error_type, "TurnTimeoutError")
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_episode_runner_and_posttrain_guards(self) -> None:
        class _RewardMock(MockRobotAdapter):
            def compute_reward(self):
                if self.done_called:
                    return (1.0, True, {"stage": "completed"})
                return (0.1, False, {"stage": "in_progress"})

        robot = _RewardMock(arms=("L", "R"))
        spec = EmbodimentSpec(robot_id="dual_arm_tabletop", arms=("L", "R"))
        runner = EpisodeRunner(
            robot,
            embodiment=spec,
            thinking=False,
            max_turns=5,
            max_actions_per_turn=5,
            max_images=2,
            turn_timeout_s=2.0,
        )
        msgs = runner.reset("Move left arm along Bezier and finish.", images={"head": "https://img/0.png"})
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")

        t1 = runner.step(
            "s = offset(None, -0.25, -0.05, 0.95)\n"
            "v = offset(None, -0.15, 0.0, 1.02)\n"
            "e = offset(None, -0.05, 0.05, 0.90)\n"
            "for i in range(1, 4):\n"
            "    robot.move('L', bezier(s, v, e, i / 3.0), mode='linear')\n"
            "print('moved')",
            next_images={"head": "https://img/1.png"},
        )
        self.assertTrue(t1.ok)
        self.assertFalse(t1.parse_error)
        self.assertEqual(t1.action_count, 3)
        self.assertEqual(t1.stdout.strip(), "moved")
        self.assertFalse(t1.terminated)

        t2 = runner.step(
            "for _ in range(10):\n    robot.open('L')",
            next_images={"head": "https://img/2.png"},
        )
        self.assertFalse(t2.ok)
        self.assertIn("ActionBudgetExceededError", t2.error or "")

        t3 = runner.step("   ", next_images={"head": "https://img/3.png"})
        self.assertFalse(t3.ok)
        self.assertTrue(t3.parse_error)

        trimmed = runner.get_messages()
        img_blocks = [
            item
            for m in trimmed
            if isinstance(m.get("content"), list)
            for item in m["content"]
            if isinstance(item, dict) and item.get("type") == "image_url"
        ]
        self.assertEqual(len(img_blocks), 2)

        t4 = runner.step("done()")
        self.assertTrue(t4.ok)
        self.assertTrue(t4.terminated)
        self.assertTrue(t4.success)
        self.assertEqual(t4.reward, 1.0)

        tel = runner.telemetry()
        self.assertEqual(tel["turns"], 4)
        self.assertEqual(tel["parse_errors"], 1)
        self.assertEqual(tel["exec_errors"], 2)
        self.assertTrue(tel["success"])

    def test_minimal_4method_subclass_and_multiview_interleaving(self) -> None:
        class _MinimalRobot(RobotAdapter):
            def __init__(self) -> None:
                self.pos = [0.0, 0.0, 0.9]
                self.rpy = [0.0, 90.0, 0.0]
                self.gripper = "open"

            def move(self, arm, pos, rpy=None, mode="plan") -> ActionReceipt:
                key = self._normalize_arm(arm, ("L",))
                self.pos = [float(v) for v in pos]
                if rpy is not None:
                    self.rpy = [float(v) for v in rpy]
                return ActionReceipt(ok=True, op="move", arm=key, pos=list(self.pos), rpy=list(self.rpy), detail={"mode": mode})

            def open(self, arm=None) -> ActionReceipt:
                self.gripper = "open"
                return ActionReceipt(ok=True, op="open", arm=self._normalize_arm(arm, ("L",)))

            def close(self, arm=None) -> ActionReceipt:
                self.gripper = "closed"
                return ActionReceipt(ok=True, op="close", arm=self._normalize_arm(arm, ("L",)))

            def state(self):
                return {
                    "done": self.done_called,
                    "arms": {"L": {"frame": "world", "xyz_m": list(self.pos), "rpy_deg": list(self.rpy), "gripper": self.gripper, "holding": False}},
                }

        mini = _MinimalRobot()
        rec = mini.delta("L", [0.05, 0.0, -0.02])
        self.assertTrue(rec.ok)
        self.assertAlmostEqual(mini.pos[0], 0.05)
        self.assertAlmostEqual(mini.pos[2], 0.88)

        spec = EmbodimentSpec(robot_id="single_arm_tabletop", arms=("L",), cameras_available=("head", "left_wrist"))
        runner = EpisodeRunner(mini, embodiment=spec, thinking=True, tool_message_mode="openai_user")
        msgs = runner.reset(
            "Grasp the cup.",
            cameras=("head", "left_wrist"),
            images={"head": "https://img/head0.png", "left_wrist": "https://img/wrist0.png"},
        )
        blocks = msgs[1]["content"]
        self.assertEqual(blocks[0]["type"], "text")
        self.assertTrue(blocks[0]["text"].startswith("[EmbodimentSpec]\n"))
        self.assertTrue(blocks[0]["text"].endswith("[cam:head]"))
        self.assertEqual(blocks[1]["type"], "image_url")
        self.assertEqual(blocks[1]["image_url"]["url"], "https://img/head0.png")
        self.assertEqual(blocks[2], {"type": "text", "text": "[cam:left_wrist]"})
        self.assertEqual(blocks[3]["type"], "image_url")
        self.assertEqual(blocks[3]["image_url"]["url"], "https://img/wrist0.png")
        self.assertTrue(blocks[4]["text"].startswith("\nGrasp the cup.\n"))

        runner.step(
            "<think>Move closer to cup.</think>\nrobot.open('L')",
            cameras=("head", "left_wrist"),
            next_images={"head": "https://img/head1.png", "left_wrist": "https://img/wrist1.png"},
        )
        hist = runner.get_messages()
        asst = hist[2]
        self.assertEqual(asst["role"], "assistant")
        self.assertEqual(asst["reasoning_content"], "Move closer to cup.")
        self.assertEqual(asst["content"], "robot.open('L')")
        self.assertNotIn("<think>", asst["content"])

        tool_m = hist[3]
        self.assertEqual(tool_m["role"], "user")
        t_blocks = tool_m["content"]
        self.assertEqual(t_blocks[0], {"type": "text", "text": "<tool_response>\n[cam:head]"})
        self.assertEqual(t_blocks[1]["type"], "image_url")
        self.assertEqual(t_blocks[2], {"type": "text", "text": "[cam:left_wrist]"})
        self.assertEqual(t_blocks[3]["type"], "image_url")
        self.assertTrue(t_blocks[4]["text"].startswith("\n{"))
        self.assertTrue(t_blocks[4]["text"].endswith("\n</tool_response>"))

    def test_trim_image_history(self) -> None:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"https://img/{i}.png"}}
                    for i in range(4)
                ]
                + [{"type": "text", "text": "go"}],
            }
        ]
        trimmed = trim_image_history(msgs, max_images=2)
        types = [item["type"] for item in trimmed[0]["content"]]
        self.assertEqual(types, ["text", "text", "image_url", "image_url", "text"])

    def test_replay_recorded_real_demos(self) -> None:
        for filename in ("real_midrobo_01_timeline.json", "real_midrobo_02_timeline.json"):
            data = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
            robot = MockRobotAdapter(arms=("L", "R"))
            ns = build_namespace(robot)
            with contextlib.redirect_stdout(io.StringIO()):
                for entry in data["turns"]:
                    exec_code(entry["code"], ns)
            self.assertGreater(len(robot.action_log), 0)
            self.assertTrue(robot.done_called)

    def test_single_arm_aliases_anchor_and_contact_stop(self) -> None:
        single = MockRobotAdapter(arms=("R",))
        self.assertEqual(single.open().arm, "R")
        self.assertEqual(single.close().arm, "R")
        self.assertEqual(single.move("right", [0.1, 0.0, 0.9]).arm, "R")
        self.assertEqual(single.move("arm", [0.12, 0.0, 0.9]).arm, "R")
        self.assertEqual(single.move("L", [0.14, 0.0, 0.9]).arm, "R")
        with self.assertRaises(ValueError):
            single.move("bogus_arm", [0.1, 0.0, 0.9])

        dual = MockRobotAdapter(arms=("L", "R"))
        self.assertEqual(dual.open("left").arm, "L")
        self.assertEqual(dual.close("right").arm, "R")
        with self.assertRaises(ValueError):
            dual.open()

        pt = dual.anchor("cup", 500, 500, "head")
        self.assertEqual(len(pt), 3)

        class _ContactMock(MockRobotAdapter):
            def __init__(self) -> None:
                super().__init__(arms=("R",))
                self.steps = 0

            def delta(self, arm: str, dxyz, drpy=(0.0, 0.0, 0.0), mode: str = "linear") -> ActionReceipt:
                self.steps += 1
                rec = super().delta(arm, dxyz, drpy=drpy, mode=mode)
                if self.steps == 2:
                    rec.contact = True
                return rec

        c_robot = _ContactMock()
        res = c_robot.descend_until_contact(step_z=-0.01, max_steps=10, min_z=0.70)
        self.assertTrue(res.ok)
        self.assertTrue(res.contact)
        self.assertEqual(res.to_dict()["contact"], True)
        self.assertEqual(c_robot.steps, 2)


if __name__ == "__main__":
    unittest.main()
