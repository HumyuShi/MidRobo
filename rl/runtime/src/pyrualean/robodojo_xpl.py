# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Modified by MidRobo Contributors (2026): retained base class `RobodojoOfficialRobot`
# required by `libero_xpl.LiberoDojoRobot` (standalone RoboDojo host is not bundled here).

"""Base robot class shared with ``libero_xpl.LiberoDojoRobot``."""

from __future__ import annotations

from typing import ClassVar

from .robodojo import RobodojoRobot


class RobodojoOfficialRobot(RobodojoRobot):
    __doc__ = RobodojoRobot.__doc__

    NAME: ClassVar[str] = "robodojo_xpl"

    def _reported_success(self) -> bool:
        return bool(self._backend.solved())


__all__ = ["RobodojoOfficialRobot"]
