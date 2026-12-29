"""Project Biscuit training contract, persona, verifiers, and held-out eval suite.

Everything in this package is designed to be open-source safe and matches the
exact native formatting and special-token IDs of ``unsloth/functiongemma-270m-it``.
"""

from .tools_spec import (
    CANONICAL_COLORS,
    COMPACT_TOOL_SCHEMAS,
    FUNCTION_GEMMA_EOS_IDS,
    FUNCTION_GEMMA_GENERATION_CONFIG,
    FUNCTION_GEMMA_SPECIAL_TOKENS,
    TOOL_SCHEMAS,
    VALID_DIRECTIONS,
    VALID_PATTERNS,
    ParsedCalls,
    ToolCall,
    canonicalize_call,
    execute_tool,
    format_argument,
    format_function_call,
    format_function_declaration,
    format_function_response,
    parse_function_calls,
    render_tool_declarations,
    validate_call,
)
from .persona import (
    STUDENT_SYSTEM_HEADER,
    TEACHER_SYSTEM_PROMPT,
    estimate_tokens,
    render_prompt,
)
from .verifiers import (
    grade_final_reply,
    grade_tool_turn,
    grpo_composite_reward,
)

__all__ = [
    "CANONICAL_COLORS",
    "COMPACT_TOOL_SCHEMAS",
    "FUNCTION_GEMMA_EOS_IDS",
    "FUNCTION_GEMMA_GENERATION_CONFIG",
    "FUNCTION_GEMMA_SPECIAL_TOKENS",
    "STUDENT_SYSTEM_HEADER",
    "TEACHER_SYSTEM_PROMPT",
    "TOOL_SCHEMAS",
    "VALID_DIRECTIONS",
    "VALID_PATTERNS",
    "ParsedCalls",
    "ToolCall",
    "canonicalize_call",
    "estimate_tokens",
    "execute_tool",
    "format_argument",
    "format_function_call",
    "format_function_declaration",
    "format_function_response",
    "grade_final_reply",
    "grade_tool_turn",
    "grpo_composite_reward",
    "parse_function_calls",
    "render_prompt",
    "render_tool_declarations",
    "validate_call",
]
