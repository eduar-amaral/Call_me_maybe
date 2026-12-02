"""Byte-level vocabulary and token ID masks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr


class Vocabulary(BaseModel):
    """Token table read from the tokenizer files.

    Qwen uses byte-level BPE: ``vocab.json`` stores bytes as printable
    characters (a space is ``Ġ``). This class converts every token back to
    its real bytes and exposes the token ID sets used to mask logits.

    Attributes:
        vocab_path: Path to ``vocab.json``. ``tokenizer.json`` must be in
            the same folder.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    NUMBER_BYTES: ClassVar[frozenset[int]] = frozenset(
        b"0123456789.-+eE"
    )
    END_TOKEN: ClassVar[str] = "<|im_end|>"

    vocab_path: Path

    _token_bytes: list[bytes] = PrivateAttr(default_factory=list)
    _base_size: int = PrivateAttr(default=0)
    _number_token_ids: Any = PrivateAttr(default=None)
    _string_token_ids: Any = PrivateAttr(default=None)
    _end_token_id: int = PrivateAttr(default=0)
    _comma_token_id: int = PrivateAttr(default=0)
    _quote_token_id: int = PrivateAttr(default=0)

    def model_post_init(self, context: Any) -> None:
        """Load the tokenizer files and build the token ID sets.

        Args:
            context: Pydantic initialization context.

        Raises:
            ValueError: If the tokenizer data is inconsistent.
            OSError: If a tokenizer file cannot be read.
        """
        tokenizer_path = self.vocab_path.with_name("tokenizer.json")

        with self.vocab_path.open(encoding="utf-8") as file:
            vocab: dict[str, int] = json.load(file)

        with tokenizer_path.open(encoding="utf-8") as file:
            added_tokens: list[dict[str, Any]] = json.load(file).get(
                "added_tokens", []
            )

        self._base_size = len(vocab)
        self._token_bytes = self.build_token_bytes(vocab, added_tokens)

        self._number_token_ids = np.array(
            [
                token_id
                for token_id in range(self._base_size)
                if self._token_bytes[token_id]
                and set(self._token_bytes[token_id]) <= self.NUMBER_BYTES
            ],
            dtype=np.int64,
        )
        # Added (special) tokens are excluded; so are tokens with line
        # breaks, because the output is a single line.
        self._string_token_ids = np.array(
            [
                token_id
                for token_id in range(self._base_size)
                if self._token_bytes[token_id]
                and b"\n" not in self._token_bytes[token_id]
                and b"\r" not in self._token_bytes[token_id]
            ],
            dtype=np.int64,
        )

        self._end_token_id = self.find_added_token(
            added_tokens, self.END_TOKEN
        )
        self._comma_token_id = self.find_token(b",")
        self._quote_token_id = self.find_token(b'"')

    @staticmethod
    def build_byte_decoder() -> dict[str, int]:
        """Build the map from byte-level BPE characters to raw bytes.

        Returns:
            Mapping from the printable character used in ``vocab.json``
            to the byte it represents.
        """
        byte_values = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        characters = byte_values.copy()
        extra = 0

        for byte in range(256):
            if byte not in byte_values:
                byte_values.append(byte)
                characters.append(256 + extra)
                extra += 1

        return {
            chr(character): byte
            for byte, character in zip(byte_values, characters)
        }

    @classmethod
    def build_token_bytes(
        cls,
        vocab: dict[str, int],
        added_tokens: list[dict[str, Any]],
    ) -> list[bytes]:
        """Build a list where each index is a token ID and the value its bytes.

        Args:
            vocab: Mapping of byte-level BPE token text to token ID.
            added_tokens: Special tokenizer tokens.

        Returns:
            Token bytes ordered by token ID.

        Raises:
            ValueError: If IDs are duplicated, missing or a token has an
                unknown character.
        """
        decoder = cls.build_byte_decoder()
        entries: list[tuple[int, bytes]] = []

        for token, token_id in vocab.items():
            try:
                raw = bytes(decoder[char] for char in token)
            except KeyError:
                raise ValueError(
                    f"Unknown byte-level character in token {token!r}"
                ) from None

            entries.append((token_id, raw))

        entries.extend(
            (item["id"], item["content"].encode("utf-8"))
            for item in added_tokens
        )

        if not entries:
            raise ValueError("Tokenizer vocabulary is empty.")

        ids = [token_id for token_id, _ in entries]

        if len(ids) != len(set(ids)):
            raise ValueError("Tokenizer contains duplicate token IDs.")

        if set(ids) != set(range(max(ids) + 1)):
            raise ValueError("Tokenizer vocabulary contains missing IDs.")

        table = [b""] * (max(ids) + 1)

        for token_id, raw in entries:
            table[token_id] = raw

        return table

    @staticmethod
    def find_added_token(
        added_tokens: list[dict[str, Any]],
        content: str,
    ) -> int:
        """Find the ID of a special token by its text.

        Args:
            added_tokens: Special tokenizer tokens.
            content: Exact token text.

        Returns:
            The token ID.

        Raises:
            ValueError: If the token does not exist.
        """
        for item in added_tokens:
            if item["content"] == content:
                return int(item["id"])

        raise ValueError(f"Missing tokenizer token: {content!r}")

    def find_token(self, raw: bytes) -> int:
        """Find the ID of a base-vocabulary token by its bytes.

        Args:
            raw: Exact token bytes.

        Returns:
            The token ID.

        Raises:
            ValueError: If the token does not exist.
        """
        for token_id in range(self._base_size):
            if self._token_bytes[token_id] == raw:
                return token_id

        raise ValueError(f"Missing vocabulary token: {raw!r}")

    @property
    def number_token_ids(self) -> np.ndarray:
        """IDs of tokens made only of number characters."""
        return np.asarray(self._number_token_ids)

    @property
    def string_token_ids(self) -> np.ndarray:
        """IDs of base tokens allowed inside a one-line string."""
        return np.asarray(self._string_token_ids)

    @property
    def end_token_id(self) -> int:
        """ID of the end-of-message token."""
        return self._end_token_id

    @property
    def comma_token_id(self) -> int:
        """ID of the comma token."""
        return self._comma_token_id

    @property
    def quote_token_id(self) -> int:
        """ID of the double-quote token."""
        return self._quote_token_id

    def get_bytes(self, token_id: int) -> bytes:
        """Get the real bytes of a token.

        Args:
            token_id: Token ID.

        Returns:
            The bytes the token stands for.

        Raises:
            IndexError: If the ID is outside the known vocabulary.
        """
        if not 0 <= token_id < len(self._token_bytes):
            raise IndexError(f"Unknown token ID: {token_id}")

        return self._token_bytes[token_id]

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs into text.

        Args:
            token_ids: Token IDs to decode.

        Returns:
            The decoded text. Invalid bytes become replacement characters.
        """
        raw = b"".join(self.get_bytes(token_id) for token_id in token_ids)
        return raw.decode("utf-8", errors="replace")
