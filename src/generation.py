"""Constrained function selection and typed parameter generation."""

from __future__ import annotations

import math
import re
from typing import Any, ClassVar

import numpy as np

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from src.llm import LanguageModel
from src.models import FunctionDefinition


class TrieNode(BaseModel):
    """Node of a token trie.

    Each path from the root spells the token ids of one allowed text.

    Attributes:
        children: Mapping from token id to the next node. Its keys are
            the only tokens allowed at this point.
        value: Text that ends at this node, or ``None`` if no allowed
            text ends here.
    """

    model_config = ConfigDict(extra="forbid")

    children: dict[int, TrieNode] = Field(default_factory=dict)
    value: str | None = None


class ConstrainedGenerator(BaseModel):
    """Generate schema-compliant function calls token by token.

    The model produces a single line of the form
    ``function_name,key: value,key: value``. At every step the logits are
    masked so that only tokens keeping the line valid can be chosen.
    Finite sets of texts (function names, booleans) are enforced with token
    tries. Open sets (numbers, strings) are enforced with pattern rules.

    Attributes:
        model: Language model wrapper used to obtain logits.
        functions: Available function definitions.
        max_new_tokens: Maximum number of tokens generated per string.
    """
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    NUM_CHARS: ClassVar[frozenset[str]] = frozenset("0123456789.-+eE")
    SUPPORTED_TYPES: ClassVar[tuple[str, ...]] = (
        "number", "integer", "string", "boolean",
    )
    MAX_NUM_TOKENS: ClassVar[int] = 20

    model: LanguageModel
    functions: list[FunctionDefinition] = Field(min_length=1)
    max_new_tokens: int = Field(default=128, gt=0)

    _functions: dict[str, FunctionDefinition] = PrivateAttr()
    _tokens: list[str] = PrivateAttr(default_factory=list)
    _stop_id: int = PrivateAttr(default=0)
    _comma_id: int = PrivateAttr(default=0)
    _quote_id: int = PrivateAttr(default=0)
    _name_trie: TrieNode = PrivateAttr(default_factory=TrieNode)
    _bool_trie: TrieNode = PrivateAttr(default_factory=TrieNode)
    _num_ids: list[int] = PrivateAttr(default_factory=list)
    _str_ids: Any = PrivateAttr(default=None)
    _system_prompt: str = PrivateAttr(default="")

    def model_post_init(self, context: Any) -> None:
        """Validate functions and build token lookup tables.

        Args:
            context: Pydantic initialization context.

        Raises:
            ValueError: If function names are duplicated or a parameter
                type is not supported.
        """
        self._functions = {
            function.name: function
            for function in self.functions
        }

        if len(self._functions) != len(self.functions):
            raise ValueError("Duplicate function names are not allowed.")

        for function in self.functions:
            for key, definition in function.parameters.items():
                if definition.type not in self.SUPPORTED_TYPES:
                    raise ValueError(
                        f"Unsupported parameter type "
                        f"'{definition.type}' in {function.name}.{key}"
                    )

        size = len(self.model.get_logits([42]))
        self._tokens = [self.model.decode([i]) for i in range(size)]

        self._stop_id = self.model.encode("<|im_end|>")[0]
        self._comma_id = self.model.encode(",")[0]
        self._quote_id = self.model.encode('"')[0]

        self._name_trie = self.build_trie(list(self._functions))
        self._bool_trie = self.build_trie(["true", "false"])
        self._num_ids = [
            i for i, text in enumerate(self._tokens)
            if text and set(text) <= self.NUM_CHARS
        ]
        self._str_ids = np.array(
            [
                i for i, text in enumerate(self._tokens)
                if text and not (
                    text.startswith("<|") and text.endswith("|>")
                )
            ],
            dtype=np.int64,
        )
        self._system_prompt = self.build_system_prompt()

    def build_trie(self, texts: list[str]) -> TrieNode:
        """Build a token trie for a finite set of allowed texts.

        Args:
            texts: Strings the model is allowed to write.

        Returns:
            The root node of the trie.

        Raises:
            RuntimeError: If a text has no tokens or two texts produce the
                same token path.
        """
        root = TrieNode()

        for text in texts:
            token_ids = self.model.encode(text)

            if not token_ids:
                raise RuntimeError(f"Empty token sequence: {text!r}")

            node = root

            for token_id in token_ids:
                node = node.children.setdefault(token_id, TrieNode())

            if node.value is not None:
                raise RuntimeError(f"Ambiguous options: {text!r}")

            node.value = text

        return root

    def describe_functions(self) -> str:
        """Describe every function on one line.

        Returns:
            Text listing name, description and parameters per function.
        """
        lines = []

        for function in self.functions:
            params = ", ".join(
                f"{key} ({definition.type})"
                for key, definition in function.parameters.items()
            )
            lines.append(
                f"- {function.name}: {function.description} "
                f"Parameters: {params or 'none'}"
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

        ids = self.model.encode(self.build_prompt(user_prompt))

        name = self.walk_trie(ids, self._name_trie)
        function = self._functions[name]

        parameters: dict[str, object] = {}

        for key, definition in function.parameters.items():
            ids.extend(self.model.encode(f",{key}: "))
            parameters[key] = self.generate_value(ids, definition.type)

        result: dict[str, object] = {
            "name": name,
            "parameters": parameters,
        }

        if not self.validate_call(result):
            raise RuntimeError(
                "Generated function call violates the schema."
            )

        return result

    def build_prompt(self, user_prompt: str) -> str:
        """Wrap a request in the chat template (thinking disabled).

        Args:
            user_prompt: Natural-language request.

        Returns:
            The full prompt text.
        """
        return (
            "<|im_start|>system\n" + self._system_prompt + "<|im_end|>\n"
            "<|im_start|>user\n" + user_prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def walk_trie(self, ids: list[int], root: TrieNode) -> str:
        """Write one of the trie's texts, token by token.

        At each node only the children (tokens that continue some allowed
        text) can be chosen. If an allowed text is also the prefix of a
        longer one, the stop or comma token is allowed too, so the model
        can end the shorter text.

        Args:
            ids: Current token sequence (extended in place).
            root: Trie holding the allowed texts.

        Returns:
            The chosen text.

        Raises:
            RuntimeError: If the trie has no valid continuation.
        """
        node = root

        while True:
            allowed = list(node.children)

            if node.value is not None:
                if not node.children:
                    return node.value

                allowed += [self._stop_id, self._comma_id]

            new_id = self.pick(ids, allowed)
            child = node.children.get(new_id)

            if child is None:
                if node.value is None:
                    raise RuntimeError("No valid trie continuation.")

                return node.value

            ids.append(new_id)
            node = child

    def pick(self, ids: list[int], allowed: Any) -> int:
        """Return the most likely token among the allowed ones.

        This is the single place where the logits are masked: tokens that
        are not allowed can never be selected.

        Args:
            ids: Current token sequence.
            allowed: Token ids that may be selected.

        Returns:
            The selected token id.

        Raises:
            RuntimeError: If no allowed token exists.
        """
        logits = np.asarray(
            self.model.get_logits(ids),
            dtype=np.float64,
        )
        allowed = np.asarray(allowed, dtype=np.int64)

        if allowed.size == 0:
            raise RuntimeError("No valid token to choose.")

        return int(allowed[int(np.argmax(logits[allowed]))])

    def generate_value(self, ids: list[int], kind: str) -> object:
        """Generate one typed value.

        Args:
            ids: Current token sequence (extended in place).
            kind: JSON type name of the value.

        Returns:
            The generated Python value.

        Raises:
            RuntimeError: If the value is not finite.
        """
        if kind == "number":
            value = float(self.generate_number(ids, True))

            if not math.isfinite(value):
                raise RuntimeError("Invalid numeric value.")

            return value

        if kind == "integer":
            return int(self.generate_number(ids, False))

        if kind == "boolean":
            return self.walk_trie(ids, self._bool_trie) == "true"

        ids.extend(self.model.encode('"'))
        return self.generate_string(ids)

    def generate_number(self, ids: list[int], allow_dot: bool) -> str:
        """Generate the text of a number.

        Generation stops when the number is complete and the model prefers
        the stop or comma token over another numeric token.

        Args:
            ids: Current token sequence (extended in place).
            allow_dot: False to generate an integer.

        Returns:
            The number text.

        Raises:
            RuntimeError: If no valid number could be generated.
        """
        number = ""

        for _ in range(self.MAX_NUM_TOKENS):
            allowed = [
                i for i in self._num_ids
                if self.is_number_prefix(
                    number + self._tokens[i], allow_dot
                )
            ]

            if self.is_complete_number(number, allow_dot):
                allowed += [self._stop_id, self._comma_id]

            new_id = self.pick(ids, allowed)

            if new_id in (self._stop_id, self._comma_id):
                break

            ids.append(new_id)
            number += self._tokens[new_id]

        while number and not self.is_complete_number(number, allow_dot):
            number = number[:-1]

        if not number:
            raise RuntimeError("Could not generate a valid number.")

        return number

    @staticmethod
    def is_number_prefix(text: str, allow_dot: bool = True) -> bool:
        """Check whether text can still become a valid number.

        Args:
            text: Number text generated so far.
            allow_dot: False to accept integers only.

        Returns:
            True if the text is a valid number prefix.
        """
        if not allow_dot:
            pattern = r"-?\d*"
        else:
            mantissa = r"(?:\d+\.?\d*|\.\d+)"
            exponent = r"(?:[eE][+-]?\d*)?"
            pattern = rf"-?(?:{mantissa}{exponent}|\.?)"

        return re.fullmatch(pattern, text) is not None

    @staticmethod
    def is_complete_number(text: str, allow_dot: bool = True) -> bool:
        """Check whether text is a finished number.

        Args:
            text: Number text generated so far.
            allow_dot: False to accept integers only.

        Returns:
            True if the text is a complete number.
        """
        if not allow_dot:
            pattern = r"-?\d+"
        else:
            pattern = r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"

        return re.fullmatch(pattern, text) is not None

    def generate_string(self, ids: list[int]) -> str:
        """Generate a string value, stopping at the closing quote.

        The opening quote must already be in ``ids``.

        Args:
            ids: Current token sequence (extended in place).

        Returns:
            The string content without quotes.
        """
        string = ""

        for _ in range(self.max_new_tokens):
            new_id = self.pick(ids, self._str_ids)
            text = self._tokens[new_id]
            end = self.find_end(string, text)

            if end is None:
                ids.append(new_id)
                string += text
                continue

            head = text[:end]
            string += head

            if head:
                ids.extend(self.model.encode(head))

            break

        ids.append(self._quote_id)
        return self.unescape(string)

    @staticmethod
    def find_end(prefix: str, text: str) -> int | None:
        """Find the first unescaped quote in a new piece of text.

        Args:
            prefix: String content generated before ``text``.
            text: New token text to search.

        Returns:
            Index of the closing quote in ``text``, or None.
        """
        escaped = False

        for char in prefix:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True

        for index, char in enumerate(text):
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return index

        return None

    @staticmethod
    def unescape(text: str) -> str:
        r"""Turn ``\"`` into a quote and ``\\`` into one backslash.

        Args:
            text: Raw string content.

        Returns:
            The unescaped text.
        """
        return re.sub(r'\\(["\\])', r"\1", text)

    def validate_call(self, data: object) -> bool:
        """Validate a complete function call.

        Args:
            data: Generated function call to validate.

        Returns:
            True if the call matches the function schema, False otherwise.
        """
        if not isinstance(data, dict):
            return False

        if set(data) != {"name", "parameters"}:
            return False

        function = self._functions.get(data["name"])
        parameters = data["parameters"]

        if function is None or not isinstance(parameters, dict):
            return False

        if set(parameters) != set(function.parameters):
            return False

        return all(
            self.matches_type(parameters[key], definition.type)
            for key, definition in function.parameters.items()
        )

    @staticmethod
    def matches_type(value: object, kind: str) -> bool:
        """Check whether a Python value matches a JSON type.

        Args:
            value: Python value to check.
            kind: JSON type name (e.g. ``"string"`` or ``"number"``).

        Returns:
            True if the value matches the JSON type, False otherwise.
        """
        if kind == "string":
            return isinstance(value, str)

        if kind == "boolean":
            return isinstance(value, bool)

        if kind == "integer":
            return isinstance(value, int) and not isinstance(value, bool)

        if kind == "number":
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )

        return False
