# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Modified by MidRobo Contributors (2026): trimmed bundled runtime closure to the
# LIBERO Pure-RGB adapter (`libero_xpl`) and calibrated RGB geometry helpers.

"""Bundled Pure-RGB subset of PyRUA-Lean (Coder branch) for MidRobo online RL.

A model drives a robot by writing Python in a persistent session bound to ``libero_xpl``
and ``MidRoboArmToolkit`` with calibrated pure-RGB camera geometry.
"""

from ._backend import Backend, CallRecord, EpisodeFinished, Ledger, ToolError
from ._robot import RobotBase
from .prompt import TaskCard, api_reference
from .robots import ROBOTS, RobotAdapter, get_adapter

__version__ = "1.0.0"

__all__ = [
    "Backend",
    "CallRecord",
    "EpisodeFinished",
    "Ledger",
    "ROBOTS",
    "RobotAdapter",
    "RobotBase",
    "TaskCard",
    "ToolError",
    "api_reference",
    "get_adapter",
    "__version__",
]
