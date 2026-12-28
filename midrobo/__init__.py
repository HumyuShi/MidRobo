"""MidRobo robot adapter SDK."""

from midrobo.adapter import ActionReceipt, MockRobotAdapter, RobotAdapter
from midrobo.primitives import (
    bezier,
    canonicalize_angle,
    canonicalize_rpy,
    lerp,
    lerp_rpy,
    offset,
    pixel_to_plane_anchor,
    triangulate,
)
from midrobo.protocol import (
    EmbodimentSpec,
    ExecutionResult,
    ParsedResponse,
    TurnTimeoutError,
    build_namespace,
    build_system_prompt,
    build_tool_message,
    build_user_message,
    encode_image_data_url,
    exec_code,
    exec_code_captured,
    extract_code,
    trim_image_history,
    validate_code,
)
from midrobo.runner import ActionBudgetExceededError, EpisodeRunner, TurnResult

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "ActionBudgetExceededError",
    "ActionReceipt",
    "EmbodimentSpec",
    "EpisodeRunner",
    "ExecutionResult",
    "MockRobotAdapter",
    "ParsedResponse",
    "RobotAdapter",
    "TurnResult",
    "TurnTimeoutError",
    "bezier",
    "build_namespace",
    "build_system_prompt",
    "build_tool_message",
    "build_user_message",
    "canonicalize_angle",
    "canonicalize_rpy",
    "encode_image_data_url",
    "exec_code",
    "exec_code_captured",
    "extract_code",
    "lerp",
    "lerp_rpy",
    "offset",
    "pixel_to_plane_anchor",
    "triangulate",
    "trim_image_history",
    "validate_code",
]
