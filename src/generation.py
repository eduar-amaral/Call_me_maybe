"""Constrained function selection and typed parameter generation."""

from __future__ import annotations

import math
import re
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from src.llm import LanguageModel
from src.models import FunctionDefinition
from src.vocabulary import Vocabulary
from src.prompts import PromptBuilder


class TrieNode(BaseModel):
    """Node of a token trie.

    Attributes:
        children: Mapping from token ID to the next node. Its keys are
            the only tokens allowed at this point.
        text: Allowed text that ends at this node, or ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    children: dict[int, TrieNode] = Field(default_factory=dict)
    text: str | None = None


class ConstrainedGenerator(BaseModel):
    """Generate schema-compliant function calls token by token.

    The model writes one line: ``function_name,key: value,key: value``.
    Finite sets of texts (function names, booleans) are enforced with token
    tries. Open sets (numbers, strings) are enforced with pattern rules.

    Attributes:
        model: Language model wrapper used to obtain logits.
        vocabulary: Token table and token ID masks.
        prompt_builder: Builder of the chat prompts.
        functions: Available function definitions.
        max_string_tokens: Maximum number of tokens generated per string.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    SUPPORTED_TYPES: ClassVar[tuple[str, ...]] = (
        "number", "integer", "string", "boolean",
    )
    MAX_NUMBER_TOKENS: ClassVar[int] = 20

    model: LanguageModel
    vocabulary: Vocabulary
    prompt_builder: PromptBuilder
    functions: list[FunctionDefinition] = Field(min_length=1)
    max_string_tokens: int = Field(default=128, gt=0)

    _function_by_name: dict[str, FunctionDefinition] = PrivateAttr()
    _function_name_trie: TrieNode = PrivateAttr(default_factory=TrieNode)
    _boolean_trie: TrieNode = PrivateAttr(default_factory=TrieNode)

    def model_post_init(self, context: Any) -> None:
        """Validate functions and build the tries and the system prompt.

        Args:
            context: Pydantic initialization context.

        Raises:
            ValueError: If function names are duplicated or a parameter
                type is not supported.
        """
        self._function_by_name = {
            function.name: function for function in self.functions
        }

        if len(self._function_by_name) != len(self.functions):
            raise ValueError("Duplicate function names are not allowed.")

        for function in self.functions:
            for key, definition in function.parameters.items():
                if definition.type not in self.SUPPORTED_TYPES:
                    raise ValueError(
                        f"Unsupported parameter type "
                        f"'{definition.type}' in {function.name}.{key}"
                    )

        self._function_name_trie = self.build_trie(
            list(self._function_by_name)
        )
        self._boolean_trie = self.build_trie(["true", "false"])

    def build_trie(self, allowed_texts: list[str]) -> TrieNode:
        """Build a token trie for a finite set of allowed texts.

        Args:
            allowed_texts: Strings the model is allowed to write.

        Returns:
            The root node of the trie.

        Raises:
            RuntimeError: If a text has no tokens or two texts produce the
                same token path.
        """
        root = TrieNode()

        for allowed_text in allowed_texts:
            token_ids = self.model.encode(allowed_text)

            if not token_ids:
                raise RuntimeError(f"Empty token sequence: {allowed_text!r}")

            node = root

            for token_id in token_ids:
                node = node.children.setdefault(token_id, TrieNode())

            if node.text is not None:
                raise RuntimeError(f"Ambiguous options: {allowed_text!r}")

            node.text = allowed_text

        return root

    def generate(self, user_prompt: str) -> dict[str, object]:
        """Generate a complete function call.

        Flow: build the prompt, choose the function name, generate each
        parameter in order, then validate the final result.

        Args:
            user_prompt: Natural-language request.

        Returns:
            Dictionary with the function ``name`` and its ``parameters``.

        Raises:
            ValueError: If the prompt is empty.
            RuntimeError: If generation fails or the result violates the
                function schema.
        """
        if not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        token_ids = self.model.encode(
            self.prompt_builder.build(user_prompt)
        )

        function_name = self.generate_from_trie(
            token_ids, self._function_name_trie
        )
        function = self._function_by_name[function_name]

        parameters: dict[str, object] = {}

        for key, definition in function.parameters.items():
            token_ids.extend(self.model.encode(f",{key}: "))
            parameters[key] = self.generate_value(token_ids, definition.type)

        call: dict[str, object] = {
            "name": function_name,
            "parameters": parameters,
        }

        if not self.validate_call(call):
            raise RuntimeError("Generated function call violates the schema.")

        return call

    def generate_from_trie(
        self,
        token_ids: list[int],
        root: TrieNode,
    ) -> str:
        """Write one of the trie's texts, token by token.

        At each node only the children can be chosen. If an allowed text
        is also the prefix of a longer one, the end or comma token is
        allowed too, so the model can finish the shorter text.

        Args:
            token_ids: Current token sequence (extended in place).
            root: Trie holding the allowed texts.

        Returns:
            The chosen text.

        Raises:
            RuntimeError: If the trie has no valid continuation.
        """
        node = root

        while True:
            allowed_ids = list(node.children)

            if node.text is not None:
                if not node.children:
                    return node.text

                allowed_ids += [
                    self.vocabulary.end_token_id,
                    self.vocabulary.comma_token_id,
                ]

            token_id = self.pick_best_token(token_ids, allowed_ids)
            next_node = node.children.get(token_id)

            if next_node is None:
                if node.text is None:
                    raise RuntimeError("No valid trie continuation.")

                return node.text

            token_ids.append(token_id)
            node = next_node

    def pick_best_token(self, token_ids: list[int], allowed_ids: Any) -> int:
        """Return the most likely token among the allowed ones.

        This is the single place where the logits are masked: tokens that
        are not allowed can never be selected.

        Args:
            token_ids: Current token sequence.
            allowed_ids: Token IDs that may be selected.

        Returns:
            The selected token ID.

        Raises:
            RuntimeError: If no allowed token exists.
        """
        logits = np.asarray(
            self.model.get_logits(token_ids),
            dtype=np.float64,
        )
        allowed = np.asarray(allowed_ids, dtype=np.int64)

        if allowed.size == 0:
            raise RuntimeError("No valid token to choose.")

        return int(allowed[int(np.argmax(logits[allowed]))])

    def generate_value(self, token_ids: list[int], json_type: str) -> object:
        """Generate one typed value.

        Args:
            token_ids: Current token sequence (extended in place).
            json_type: JSON type name of the value.

        Returns:
            The generated Python value.

        Raises:
            RuntimeError: If the value is not finite.
        """
        if json_type == "number":
            value = float(self.generate_number_text(token_ids, True))

            if not math.isfinite(value):
                raise RuntimeError("Invalid numeric value.")

            return value

        if json_type == "integer":
            return int(self.generate_number_text(token_ids, False))

        if json_type == "boolean":
            chosen = self.generate_from_trie(token_ids, self._boolean_trie)
            return chosen == "true"

        token_ids.append(self.vocabulary.quote_token_id)
        return self.generate_string(token_ids)

    def generate_number_text(
        self,
        token_ids: list[int],
        allow_decimal: bool,
    ) -> str:
        """Generate the text of a number.

        Generation stops when the number is complete and the model prefers
        the end or comma token over another numeric token.

        Args:
            token_ids: Current token sequence (extended in place).
            allow_decimal: False to generate an integer.

        Returns:
            The number text.

        Raises:
            RuntimeError: If no valid number could be generated.
        """
        number_text = ""
        stop_ids = [
            self.vocabulary.end_token_id,
            self.vocabulary.comma_token_id,
        ]

        for _ in range(self.MAX_NUMBER_TOKENS):
            allowed_ids = [
                int(token_id)
                for token_id in self.vocabulary.number_token_ids
                if self.is_valid_number_prefix(
                    number_text + self.vocabulary.decode([int(token_id)]),
                    allow_decimal,
                )
            ]

            if self.is_complete_number(number_text, allow_decimal):
                allowed_ids += stop_ids

            token_id = self.pick_best_token(token_ids, allowed_ids)

            if token_id in stop_ids:
                break

            token_ids.append(token_id)
            number_text += self.vocabulary.decode([token_id])

        while number_text and not self.is_complete_number(
            number_text, allow_decimal
        ):
            number_text = number_text[:-1]

        if not number_text:
            raise RuntimeError("Could not generate a valid number.")

        return number_text

    @staticmethod
    def is_valid_number_prefix(text: str, allow_decimal: bool = True) -> bool:
        """Check whether text can still become a valid number.

        Args:
            text: Number text generated so far.
            allow_decimal: False to accept integers only.

        Returns:
            True if the text is a valid number prefix.
        """
        if not allow_decimal:
            pattern = r"-?\d*"
        else:
            mantissa = r"(?:\d+\.?\d*|\.\d+)"
            exponent = r"(?:[eE][+-]?\d*)?"
            pattern = rf"-?(?:{mantissa}{exponent}|\.?)"

        return re.fullmatch(pattern, text) is not None

    @staticmethod
    def is_complete_number(text: str, allow_decimal: bool = True) -> bool:
        """Check whether text is a finished number.

        Args:
            text: Number text generated so far.
            allow_decimal: False to accept integers only.

        Returns:
            True if the text is a complete number.
        """
        if not allow_decimal:
            pattern = r"-?\d+"
        else:
            pattern = r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"

        return re.fullmatch(pattern, text) is not None

    def generate_string(self, token_ids: list[int]) -> str:
        """Generate a string value, stopping at the closing quote.

        The opening quote must already be in ``token_ids``. Content is kept
        as bytes and decoded once at the end, because a token can hold half
        of a multi-byte character.

        Args:
            token_ids: Current token sequence (extended in place).

        Returns:
            The string content without quotes.
        """
        content = b""

        for _ in range(self.max_string_tokens):
            token_id = self.pick_best_token(
                token_ids, self.vocabulary.string_token_ids
            )
            token_bytes = self.vocabulary.get_bytes(token_id)
            quote_index = self.find_closing_quote(content, token_bytes)

            if quote_index is None:
                token_ids.append(token_id)
                content += token_bytes
                continue

            kept_bytes = token_bytes[:quote_index]
            content += kept_bytes

            if kept_bytes:
                token_ids.extend(
                    self.model.encode(
                        kept_bytes.decode("utf-8", errors="ignore")
                    )
                )

            break

        token_ids.append(self.vocabulary.quote_token_id)
        return self.unescape_string(content.decode("utf-8", errors="replace"))

    @staticmethod
    def find_closing_quote(content: bytes, token_bytes: bytes) -> int | None:
        """Find the first unescaped quote in a new piece of bytes.

        Args:
            content: String bytes generated before ``token_bytes``.
            token_bytes: New token bytes to search.

        Returns:
            Index of the closing quote in ``token_bytes``, or None.
        """
        backslash = ord("\\")
        quote = ord('"')
        escaped = False

        for byte in content:
            if escaped:
                escaped = False
            elif byte == backslash:
                escaped = True

        for index, byte in enumerate(token_bytes):
            if escaped:
                escaped = False
            elif byte == backslash:
                escaped = True
            elif byte == quote:
                return index

        return None

    @staticmethod
    def unescape_string(content: str) -> str:
        r"""Turn ``\"`` into a quote and ``\\`` into one backslash.

        Args:
            content: Raw string content.

        Returns:
            The unescaped text.
        """
        return re.sub(r'\\(["\\])', r"\1", content)

    def validate_call(self, call: object) -> bool:
        """Validate a complete function call.

        Args:
            call: Generated function call to validate.

        Returns:
            True if the call matches the function schema, False otherwise.
        """
        if not isinstance(call, dict):
            return False

        if set(call) != {"name", "parameters"}:
            return False

        function = self._function_by_name.get(call["name"])
        parameters = call["parameters"]

        if function is None or not isinstance(parameters, dict):
            return False

        if set(parameters) != set(function.parameters):
            return False

        return all(
            self.matches_type(parameters[key], definition.type)
            for key, definition in function.parameters.items()
        )

    @staticmethod
    def matches_type(value: object, json_type: str) -> bool:
        """Check whether a Python value matches a JSON type.

        Args:
            value: Python value to check.
            json_type: JSON type name (``"string"``, ``"number"``...).

        Returns:
            True if the value matches the JSON type, False otherwise.
        """
        if json_type == "string":
            return isinstance(value, str)

        if json_type == "boolean":
            return isinstance(value, bool)

        if json_type == "integer":
            return isinstance(value, int) and not isinstance(value, bool)

        if json_type == "number":
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )

        return False
