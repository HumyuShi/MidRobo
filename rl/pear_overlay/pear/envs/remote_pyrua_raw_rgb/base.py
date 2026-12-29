from __future__ import annotations

import base64
import io
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from pear.sim.env import EpisodeLost, StatefulEnv
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import ServerContext
from pear.utils.ray_utils import ON_RAY_HEAD

logger = logging.getLogger(__name__)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def decode_b64_rgb(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"HTTP error calling {url}: {type(exc).__name__}: {exc}") from exc


class RemoteHttpPyruaEnv(StatefulEnv):
    """Lightweight PEAR StatefulEnv proxy backed by a pool of persistent remote HTTP Isaac Sim servers.

    Architecture:
      - Runs 1 Ray Server actor on the Ray head node (`num_cpus=0`, `resources=ON_RAY_HEAD`), consuming
        ZERO GPUs and ZERO LIBERO CPU slots on rollout nodes.
      - Spawns one lightweight Python `SimulatorProcess` per configured remote HTTP endpoint.
      - Each `SimulatorProcess` exclusively owns one remote HTTP endpoint (`_WORKER_ENDPOINT`), giving
        strict 1-to-1 mutual exclusion per Isaac Sim server via PEAR's native `Server` pool locking.
      - Any transport/timeout/5xx error raises `EpisodeLost` so PEAR cleanly restarts the trajectory on
        another available endpoint.
    """

    ENDPOINTS_ENV_VAR: str = ""
    DEFAULT_ENDPOINTS: tuple[str, ...] = ()

    SERVER_RESOURCES = {"num_cpus": 0, "resources": ON_RAY_HEAD}
    START_TIMEOUT_S = 240.0
    OPEN_TIMEOUT_S = 180.0
    STEP_TIMEOUT_S = 180.0
    MAX_TURNS = 16
    MAX_CONSECUTIVE_ERRS = 5

    SCHEMA: dict[str, tuple[str, ...]] = {}
    ENVIRONMENT_PROMPT = ""
    LOG_KEYS = ("turns", "solved", "sandbox_flagged")

    # Populated inside each SimulatorProcess by process_context()
    _WORKER_ENDPOINT: str = ""
    _WORKER_MAX_TURNS: int = 16
    _WORKER_PORT_TAG: str = "0"

    @classmethod
    def _resolve_endpoints(cls, config: dict[str, Any]) -> list[str]:
        raw = config.get("endpoints")
        if isinstance(raw, (list, tuple)) and raw:
            return [str(x).strip().rstrip("/") for x in raw if str(x).strip()]
        if isinstance(raw, str) and raw.strip():
            return [x.strip().rstrip("/") for x in raw.split(",") if x.strip()]
        if cls.ENDPOINTS_ENV_VAR and os.environ.get(cls.ENDPOINTS_ENV_VAR, "").strip():
            return [x.strip().rstrip("/") for x in os.environ[cls.ENDPOINTS_ENV_VAR].split(",") if x.strip()]
        return [x.rstrip("/") for x in cls.DEFAULT_ENDPOINTS]

    @classmethod
    def server_n(cls, config: dict[str, Any], cluster_resources: dict[str, float]) -> int:
        endpoints = cls._resolve_endpoints(config)
        if not endpoints:
            raise RuntimeError(f"{cls.__name__} requires at least one HTTP endpoint in config['endpoints'] or {cls.ENDPOINTS_ENV_VAR}")
        return 1

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int | None:
        cap = config.get("session_cap")
        if cap is not None:
            return int(cap)
        endpoints = cls._resolve_endpoints(config)
        if not endpoints:
            return None
        # PearTrainer._take_tool_room checks free_sessions_by_tool[tool] >= rollout_n (default 8).
        # Round up to a multiple of 8 so a remote env with 1-4 Isaac Sim servers is never starved.
        return max(8, ((len(endpoints) * 2 + 7) // 8) * 8)

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        endpoints = cls._resolve_endpoints(context.config)
        if not endpoints:
            raise RuntimeError(f"{cls.__name__}: no remote HTTP endpoints configured")
        max_turns = str(context.config.get("max_turns", cls.MAX_TURNS))
        variables = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONUNBUFFERED": "1",
        }
        for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            variables.pop(k, None)

        processes = [
            SimulatorProcess(
                f"http-{idx}",
                cls,
                sys.executable,
                [ep, max_turns],
                variables,
                SimulatorProcess.PEAR_ROOT,
                context.log_dir,
            )
            for idx, ep in enumerate(endpoints)
        ]
        return processes, len(processes)

    @classmethod
    @contextmanager
    def process_context(cls, context_args: list[str]) -> Iterator[None]:
        endpoint = context_args[0].rstrip("/")
        max_turns = int(context_args[1]) if len(context_args) > 1 else cls.MAX_TURNS
        parsed = urlparse(endpoint)
        cls._WORKER_ENDPOINT = endpoint
        cls._WORKER_MAX_TURNS = max_turns
        cls._WORKER_PORT_TAG = str(parsed.port or "http")

        # Verify remote HTTP server is reachable before announcing ready to PEAR Server
        # Allow up to 180s so a supervised Isaac Sim server rebooting after PhysX exit(42)
        # finishes warming up cleanly without tripping Server.__init__ 3x retry limit.
        last_err: Exception | None = None
        for _ in range(90):
            try:
                res = http_json(f"{endpoint}/health", payload=None, timeout=10.0)
                if res.get("ok"):
                    last_err = None
                    break
                last_err = RuntimeError(f"unhealthy response from {endpoint}/health: {res}")
            except Exception as exc:
                last_err = exc
            time.sleep(2.0)

        if last_err is not None:
            raise RuntimeError(f"{cls.__name__} failed health check on {endpoint}: {last_err}") from last_err

        yield

    def _call_remote(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        ep = self._WORKER_ENDPOINT
        if not ep:
            raise EpisodeLost(f"{type(self).__name__}: _WORKER_ENDPOINT not initialized")
        try:
            res = http_json(f"{ep}{path}", payload=payload, timeout=timeout)
        except Exception as exc:
            raise EpisodeLost(f"{type(self).__name__} remote {ep}{path} failed: {exc}") from exc
        if not isinstance(res, dict):
            raise EpisodeLost(f"{type(self).__name__} remote {ep}{path} returned non-dict")
        return res
