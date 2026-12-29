from __future__ import annotations

import time
from typing import Any

from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import InvalidAction
from pear.envs.tool import EnvironmentTool
from pear.sim.schemas import EnvResult


class PyruaEnvironmentTool(EnvironmentTool):
    """EnvironmentTool adapter for MidRobo / PyRUA-Lean Python code-block environments.

    Subclasses ``EnvironmentTool`` with zero modifications to PEAR core:
      - builds the MidRobo PyRUA-Lean system prompt via ``env_class.build_system_prompt``
      - validates ``{"code": str}`` actions instead of fixed JSON delta-pose schemas
      - formats user turns with ``[cam:head]`` / ``[cam:right_wrist]`` images + ``obs_text``
    """

    def system_prompt(self, result: EnvResult) -> str:
        return self.env_class.build_system_prompt(result)

    async def step(self, episode: Episode, action: Any) -> tuple[list[dict[str, Any]] | None, EnvResult]:
        steps_before, start_time = len(episode.actions), time.monotonic()
        if not isinstance(action, dict) or not isinstance(action.get("code"), str) or not action["code"].strip():
            raise InvalidAction("action must be a JSON object with a non-empty string 'code' field")

        result = await self.client.step(episode.uid, action)
        self._log_call(episode, steps_before, action, result, time.monotonic() - start_time)

        return self._observation(result), result

    def _observation(self, result: EnvResult) -> list[dict[str, Any]] | None:
        if result["images"] is None:
            return None

        blocks: list[dict[str, Any]] = []
        for name, image in zip(self.env_class.CAMERAS, result["images"]):
            blocks.append({"type": "text", "text": f"[{name}]"})
            blocks.append({"type": "image", "image": image})

        obs_text = str(result.get("obs_text") or "")
        if obs_text:
            blocks.append({"type": "text", "text": "\n" + obs_text})

        return blocks
