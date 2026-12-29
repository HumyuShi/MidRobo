import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import InvalidAction
from pear.agent_loop.python_tool_parser import Qwen3_8PyruaToolParser
from pear.agent_loop.tool_parser import NoToolCall
from pear.envs.libero_pyrua.tool import PyruaEnvironmentTool
from pear.envs.libero_pyrua_raw_rgb.env import LiberoPyruaRawRgbEnv
from verl.experimental.agent_loop.tool_parser import ToolParser

TOOLS = [SimpleNamespace(function=SimpleNamespace(name="pear.envs.libero_pyrua_raw_rgb.env.LiberoPyruaRawRgbEnv"))]


class CharacterTokenizer:
    def decode(self, ids: list[int]) -> str:
        return "".join(chr(code_point) for code_point in ids)


def _parse(text: str) -> tuple[str, list]:
    return asyncio.run(Qwen3_8PyruaToolParser(CharacterTokenizer()).parse([ord(c) for c in text], TOOLS))


def test_registered_under_qwen3_8_pyrua():
    assert ToolParser.get_tool_parser("qwen3_8_pyrua", CharacterTokenizer()).__class__ is Qwen3_8PyruaToolParser


def test_raw_python_after_think():
    raw = "<think>\nLocate bowl in head RGB.\n</think>\nbowl = anchor('bowl', 480, 560, height=0.06)\nrobot.open('R')<|im_end|>"
    _, calls = _parse(raw)
    assert len(calls) == 1
    assert calls[0].name == TOOLS[0].function.name
    assert json.loads(calls[0].arguments) == {
        "code": "bowl = anchor('bowl', 480, 560, height=0.06)\nrobot.open('R')"
    }


def test_raw_python_with_minor_syntax_typo_forwards_to_repl():
    raw = "Reasoning only without open tag.\n</think>\nfor tgt in waypoints_bad?:\n    robot.move('R', tgt, mode='linear')<|im_end|>"
    _, calls = _parse(raw)
    assert len(calls) == 1
    assert "robot.move('R', tgt, mode='linear')" in json.loads(calls[0].arguments)["code"]


def test_fenced_python_after_think():
    raw = "<think>\nUse fenced block.\n</think>\nHere is the code:\n```python\nr = robot.close('R')\nprint(r)\n```"
    _, calls = _parse(raw)
    assert json.loads(calls[0].arguments) == {"code": "r = robot.close('R')\nprint(r)"}


def test_done_tokens_normalized():
    for tok in ("DONE", "done", "done()", "```python\ndone()\n```"):
        _, calls = _parse(f"<think>looks good</think>\n{tok}")
        assert json.loads(calls[0].arguments) == {"code": "done()"}


def test_rejects_unclosed_think_or_plain_prose():
    for bad in (
        "<think>still thinking without closing",
        "<think>done thinking</think>\nI think we should pick up the bowl carefully.",
        "<think>done thinking</think>\n   ",
        "<think>done thinking</think>\nok",
    ):
        with pytest.raises(NoToolCall):
            _parse(bad)


def test_pyrua_environment_tool_formats_observation_and_validates_action(monkeypatch, tmp_path):
    class FakeClient:
        def __init__(self, env_class):
            self.env_class = env_class
            self.calls = []

        async def open(self, uid, env_args):
            self.calls.append(("open", uid, env_args))
            return {
                "images": [Image.new("RGB", (16, 16)), Image.new("RGB", (16, 16))],
                "state": {"R": {"xyz": [0.0, 0.0, 1.0]}},
                "actions": [],
                "rewards": [],
                "done": False,
                "executed": 0,
                "outcome": None,
                "instruction": "pick up the bowl",
                "obs_text": "pick up the bowl\nInitial state: {}",
                "turns": 0,
                "solved": False,
                "sandbox_flagged": False,
            }

        async def step(self, uid, action):
            self.calls.append(("step", uid, action))
            return {
                "images": None,
                "state": {"R": {"xyz": [0.0, 0.0, 1.0]}},
                "actions": [0, 0],
                "rewards": [1.0],
                "done": True,
                "executed": 2,
                "outcome": "done",
                "instruction": "pick up the bowl",
                "obs_text": "",
                "turns": 1,
                "solved": True,
                "sandbox_flagged": False,
            }

        async def close(self, uid):
            self.calls.append(("close", uid))

    monkeypatch.setattr(LiberoPyruaRawRgbEnv, "CLIENT_CLASS_PATH", "pear.sim.client.StatefulClient")
    monkeypatch.setattr(
        "pkgutil.resolve_name",
        lambda p: FakeClient if p == "pear.sim.client.StatefulClient" else LiberoPyruaRawRgbEnv,
    )

    tool = PyruaEnvironmentTool(
        {"env_class": "pear.envs.libero_pyrua_raw_rgb.env.LiberoPyruaRawRgbEnv", "log_dir": str(tmp_path)}
    )
    ep = Episode({"suite": "libero_spatial", "task_id": 0, "trial_id": 0})
    obs, res0 = asyncio.run(tool.open(ep))
    assert "[EmbodimentSpec]" in tool.system_prompt(res0)
    assert obs[0]["text"] == "[cam:head]"
    assert obs[2]["text"] == "[cam:right_wrist]"
    assert "Initial state" in obs[4]["text"]

    with pytest.raises(InvalidAction):
        asyncio.run(tool.step(ep, {"code": "   "}))

    obs1, res1 = asyncio.run(tool.step(ep, {"code": "robot.open('R')"}))
    assert obs1 is None
    assert Episode.is_success(res1) is True
