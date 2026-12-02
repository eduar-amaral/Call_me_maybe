"""Prompt construction for the function-calling model."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, PrivateAttr

from src.models import FunctionDefinition


class PromptBuilder(BaseModel):
    """Build the chat prompts sent to the model.

    The system prompt depends only on the function definitions, so it is
    built once and reused for every request.

    Attributes:
        functions: Available function definitions.
    """

    model_config = ConfigDict(extra="forbid")

    SYSTEM_START: ClassVar[str] = "<|im_start|>system\n"
    USER_START: ClassVar[str] = "<|im_start|>user\n"
    ASSISTANT_START: ClassVar[str] = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    TURN_END: ClassVar[str] = "<|im_end|>\n"

    functions: list[FunctionDefinition]

    _system_prompt: str = PrivateAttr(default="")

    def model_post_init(self, context: Any) -> None:
        """Build the system prompt once.

        Args:
            context: Pydantic initialization context.
        """
        self._system_prompt = self.build_system_prompt()

    def describe_functions(self) -> str:
        """Describe every function on one line.

        Returns:
            Text listing name, description and parameters per function.
        """
        lines = []

        for function in self.functions:
            parameters = ", ".join(
                f"{key} ({definition.type})"
                for key, definition in function.parameters.items()
            )
            lines.append(
                f"- {function.name}: {function.description} "
                f"Parameters: {parameters or 'none'}"
            )

        return "\n".join(lines)

    def build_system_prompt(self) -> str:
        """Build the system prompt with rules, examples and functions.

        Returns:
            The system prompt text.
        """
        return (
            "You are a function-calling assistant.\n"
            "Choose the one function that fits the user's request, then "
            "extract its arguments from the request.\n"
            "Reply with a single line: the function name, then each "
            "argument as ,key: value\n"
            "Rules:\n"
            "- Copy values from the request. Never calculate or solve "
            "anything.\n"
            "- Strings go in double quotes. Numbers have no quotes.\n"
            "- Booleans are true or false, with no quotes.\n"
            "- Write a string exactly as it appears in the request, "
            "without changes.\n"
            "- Regex patterns must be short and simple, with a single "
            "backslash (like \\d).\n"
            "- Nothing else: no explanations.\n"
            "Example (a different function list):\n"
            "Request: Remove the digits from \"a1b2\"\n"
            "Answer: fn_strip,text: \"a1b2\",pattern: \"\\d\"\n"
            "Request: Add 7 and 1.5\n"
            "Answer: fn_sum,x: 7,y: 1.5\n"
            "Functions:\n"
            f"{self.describe_functions()}"
        )

    def build(self, user_prompt: str) -> str:
        """Wrap a request in the chat template (thinking disabled).

        Args:
            user_prompt: Natural-language request.

        Returns:
            The full prompt text.
        """
        return (
            f"{self.SYSTEM_START}{self._system_prompt}{self.TURN_END}"
            f"{self.USER_START}{user_prompt}{self.TURN_END}"
            f"{self.ASSISTANT_START}"
        )
