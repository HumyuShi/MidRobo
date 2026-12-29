from __future__ import annotations

import ast
import json
import re

from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.ray_utils import get_event_loop

from pear.agent_loop.tool_parser import NoToolCall


class PythonBlockToolParser(ToolParser):
    """verl ToolParser for MidRobo / PyRUA-Lean Python code-block episodes.

    Accepts both raw Python (MidRobo native style) and fenced ```python / ``` blocks (general VLM style)
    after the last THINK_END marker, and wraps the extracted code as ``{"code": ...}`` JSON so
    ``PearAgentLoop`` can execute it without modification.
    """

    THINK_END: str | None = None
    FENCED_CODE_PATTERN = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
    SPECIAL_TOKEN_PATTERN = re.compile(r"<\|(?:im_end|im_start|endoftext|end_of_text|eot_id|pad)\|>")
    API_CALL_PATTERN = re.compile(
        r"\b(?:robot\.\w+|perceive_scene|anchor|refine|project|epipolar|ray_to_plane|triangulate|set_table_z|descend_until_contact|offset|lerp|lerp_rpy|bezier|done)\s*\("
    )
    DONE_TOKENS = frozenset({"done", "done()"})

    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        try:
            return await self.parse(responses_ids, tools)
        except NoToolCall as exc:
            return exc.text, []

    @classmethod
    def extract_code(cls, text: str) -> tuple[str, str]:
        """Returns ``(answer, code)`` or raises ``NoToolCall`` when the generation contains no usable Python."""
        cleaned = cls.SPECIAL_TOKEN_PATTERN.sub("", text)
        if cls.THINK_END:
            if cls.THINK_END in cleaned:
                answer = cleaned.rpartition(cls.THINK_END)[2].strip()
            elif "<think>" in cleaned:
                raise NoToolCall("unclosed <think> block", text, "")
            else:
                answer = cleaned.strip()
        else:
            answer = cleaned.strip()

        if not answer:
            raise NoToolCall("empty answer after thinking", text, answer)

        fenced = cls.FENCED_CODE_PATTERN.findall(answer)
        if fenced:
            code = fenced[-1].strip()
            if not code:
                raise NoToolCall("empty fenced code block", text, answer)
            if code.lower() in cls.DONE_TOKENS:
                return answer, "done()"
            return answer, code

        code = answer.strip()
        if code.lower() in cls.DONE_TOKENS:
            return answer, "done()"

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            # If the model clearly emitted MidRobo Python API calls with a minor syntax typo under temp=1.0
            # exploration, forward it to the REPL so it receives the SyntaxError traceback and can self-correct.
            if cls.API_CALL_PATTERN.search(code):
                return answer, code
            raise NoToolCall(
                f"no fenced ```python block and raw text is not valid Python ({exc.msg} at line {exc.lineno})",
                text,
                answer,
            ) from None

        if not tree.body:
            raise NoToolCall("empty Python body", text, answer)

        # Reject bare single-token prose like "ok" or a bare string literal that isn't an action.
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
            expr_val = tree.body[0].value
            if isinstance(expr_val, (ast.Constant, ast.Name)):
                raise NoToolCall("bare expression without robot/python action", text, answer)

        return answer, code

    async def parse(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema]
    ) -> tuple[str, list[FunctionCall]]:
        text = await get_event_loop().run_in_executor(None, self.tokenizer.decode, responses_ids)
        _, code = self.extract_code(text)
        tool_name = tools[0].function.name if tools else "python"
        return text, [FunctionCall(name=tool_name, arguments=json.dumps({"code": code}, ensure_ascii=False))]


@ToolParser.register("qwen3_8_pyrua")
class Qwen3_8PyruaToolParser(PythonBlockToolParser):
    """Qwen3.8 / MidRobo Python code-block answer parser (rollout.multi_turn.format=qwen3_8_pyrua)."""

    THINK_END = "</think>"
