from __future__ import annotations

import json
import re
import weakref
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol


class TokenizerLike(Protocol):
    pad_token_id: int | None
    eos_token_id: int | None
    all_special_ids: list[int]

    def get_vocab(self) -> dict[str, int]: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str: ...

    def convert_tokens_to_string(self, tokens: list[str]) -> str: ...


SurfaceDecoder = Callable[[TokenizerLike, str, int], bytes | None]


class TokenSurfaceError(ValueError):
    pass


def _bytes_to_unicode() -> dict[int, str]:
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_values = byte_values[:]
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            unicode_values.append(256 + extra)
            extra += 1
    return dict(zip(byte_values, map(chr, unicode_values)))


_BYTELEVEL_REVERSE = {character: value for value, character in _bytes_to_unicode().items()}
_BYTE_FALLBACK = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+$")


def _decode_bytelevel(token: str) -> bytes | None:
    try:
        return bytes(_BYTELEVEL_REVERSE[character] for character in token)
    except KeyError:
        return None


def _decode_metaspace(token: str) -> bytes | None:
    if _BYTE_FALLBACK.fullmatch(token):
        return bytes(int(token[index + 3 : index + 5], 16) for index in range(0, len(token), 6))
    return token.replace("▁", " ").encode("utf-8")


def _decode_wordpiece(token: str) -> bytes:
    return token.removeprefix("##").encode("utf-8")


def _backend_types(tokenizer: TokenizerLike) -> set[str]:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return set()
    try:
        config = json.loads(backend.to_str())
    except (TypeError, ValueError):
        return set()

    found: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, dict):
            type_name = value.get("type")
            if isinstance(type_name, str):
                found.add(type_name)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(config)
    return found


def _select_decoder(tokenizer: TokenizerLike, vocab: dict[str, int]) -> SurfaceDecoder:
    backend_types = _backend_types(tokenizer)
    sample = tuple(vocab)[: min(4096, len(vocab))]
    if "ByteLevel" in backend_types or any("Ġ" in token for token in sample):
        return lambda _tokenizer, token, _token_id: _decode_bytelevel(token)
    if "Metaspace" in backend_types or any("▁" in token for token in sample):
        return lambda _tokenizer, token, _token_id: _decode_metaspace(token)
    if "WordPiece" in backend_types or any(token.startswith("##") for token in sample):
        return lambda _tokenizer, token, _token_id: _decode_wordpiece(token)

    def generic(current: TokenizerLike, token: str, _token_id: int) -> bytes | None:
        try:
            return current.convert_tokens_to_string([token]).encode("utf-8")
        except (AttributeError, TypeError, UnicodeError):
            return None

    return generic


@dataclass(frozen=True)
class TokenizerVocabulary:
    tokenizer: TokenizerLike
    surface_to_id: dict[bytes, int]
    id_to_surface: dict[int, bytes]
    name: str

    @classmethod
    def build(
        cls,
        tokenizer: TokenizerLike,
        *,
        surface_decoder: SurfaceDecoder | None = None,
    ) -> "TokenizerVocabulary":
        vocab = tokenizer.get_vocab()
        decoder = surface_decoder or _select_decoder(tokenizer, vocab)
        backend_types = _backend_types(tokenizer)
        special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
        surface_to_id: dict[bytes, int] = {}
        id_to_surface: dict[int, bytes] = {}

        for token, token_id in vocab.items():
            if token_id in special_ids:
                continue
            primary_surface = decoder(tokenizer, token, token_id)
            surfaces = {primary_surface} if primary_surface else set()
            try:
                standalone = tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ).encode("utf-8")
            except (AttributeError, TypeError, UnicodeError):
                standalone = b""
            if standalone:
                surfaces.add(standalone)
            if (
                ("WordPiece" in backend_types or token.startswith("##"))
                and not token.startswith("##")
                and primary_surface
            ):
                surfaces.add(b" " + primary_surface)
            if not surfaces:
                continue
            id_to_surface[token_id] = primary_surface or min(surfaces, key=len)
            for surface in surfaces:
                previous = surface_to_id.get(surface)
                if previous is None or token_id < previous:
                    surface_to_id[surface] = token_id

        name = str(
            getattr(tokenizer, "name_or_path", None)
            or getattr(tokenizer, "__class__", type(tokenizer)).__name__
        )
        return cls(tokenizer, surface_to_id, id_to_surface, name)

    def canonical_surfaces(self, text: str) -> tuple[list[int], list[bytes]]:
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        try:
            surfaces = [self.id_to_surface[token_id] for token_id in ids]
        except KeyError as exc:
            raise TokenSurfaceError(
                f"{self.name} produced token ID {exc.args[0]} without an exact byte surface"
            ) from exc
        if b"".join(surfaces) != text.encode("utf-8"):
            surfaces = self._canonical_surfaces_from_offsets(text, ids)
        return ids, surfaces

    def _canonical_surfaces_from_offsets(
        self,
        text: str,
        ids: list[int],
    ) -> list[bytes]:
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None or not hasattr(backend, "encode"):
            raise TokenSurfaceError(
                f"{self.name} canonical token surfaces do not reconstruct the input "
                "exactly; provide a custom surface_decoder for this tokenizer"
            )
        encoding = backend.encode(text, add_special_tokens=False)
        if list(encoding.ids) != ids:
            raise TokenSurfaceError(
                f"{self.name} backend IDs differ from tokenizer.encode IDs"
            )

        char_to_byte = [0]
        for character in text:
            char_to_byte.append(
                char_to_byte[-1] + len(character.encode("utf-8"))
            )
        text_bytes = text.encode("utf-8")
        surfaces: list[bytes] = []
        cursor = 0
        for index, (_start, end) in enumerate(encoding.offsets):
            byte_end = max(cursor, min(char_to_byte[end], len(text_bytes)))
            if index == len(encoding.offsets) - 1:
                byte_end = len(text_bytes)
            surfaces.append(text_bytes[cursor:byte_end])
            cursor = byte_end
        if b"".join(surfaces) != text_bytes or any(
            not surface for surface in surfaces
        ):
            raise TokenSurfaceError(
                f"{self.name} produced overlapping or empty canonical byte spans; "
                "provide a custom surface_decoder"
            )
        return surfaces

    def validate(self, ids: list[int], expected: bytes) -> None:
        try:
            decoded = self.tokenizer.decode(
                ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            decoded = self.tokenizer.decode(ids)
        if decoded.encode("utf-8") != expected:
            raise TokenSurfaceError(
                f"{self.name} decoded an aligned sample to a different byte string"
            )

_ADAPTER_CACHE: weakref.WeakKeyDictionary[object, TokenizerVocabulary] = weakref.WeakKeyDictionary()


def cached_vocabulary(
    tokenizer: TokenizerLike,
    *,
    surface_decoder: SurfaceDecoder | None = None,
) -> TokenizerVocabulary:
    if surface_decoder is not None:
        return TokenizerVocabulary.build(tokenizer, surface_decoder=surface_decoder)
    try:
        cached = _ADAPTER_CACHE.get(tokenizer)
    except TypeError:
        cached = None
    if cached is None:
        cached = TokenizerVocabulary.build(tokenizer)
        try:
            _ADAPTER_CACHE[tokenizer] = cached
        except TypeError:
            pass
    return cached


@dataclass(frozen=True)
class AlignedToken:
    surface: bytes
    ids: tuple[int, ...]


class ByteTrie:
    _VALUE = -1

    def __init__(self, tokens: Iterable[AlignedToken]):
        self.root: dict[int, dict] = {}
        for token in tokens:
            node = self.root
            for value in token.surface:
                node = node.setdefault(value, {})
            node[self._VALUE] = token

    def matches(self, text: bytes, start: int, stop: int | None = None) -> list[tuple[int, AlignedToken]]:
        limit = len(text) if stop is None else stop
        node = self.root
        matches: list[tuple[int, AlignedToken]] = []
        for position in range(start, limit):
            child = node.get(text[position])
            if child is None:
                break
            node = child
            token = node.get(self._VALUE)
            if token is not None:
                matches.append((position + 1, token))
        return matches


class AlignedVocabulary:
    """Join token IDs by exact decoded UTF-8 surface, not raw vocab spelling."""

    def __init__(self, vocabularies: Iterable[TokenizerVocabulary]):
        self.vocabularies = tuple(vocabularies)
        if len(self.vocabularies) < 2:
            raise ValueError("A student and at least one teacher tokenizer are required")

        by_surface: dict[bytes, AlignedToken] = {}
        for surface in self.vocabularies[0].surface_to_id:
            ids: list[int] = []
            for vocabulary in self.vocabularies:
                token_id = vocabulary.surface_to_id.get(surface)
                if token_id is None:
                    break
                ids.append(token_id)
            else:
                by_surface[surface] = AlignedToken(surface, tuple(ids))

        if not by_surface:
            raise TokenSurfaceError(
                "The tokenizers have no tokens with a shared decoded byte surface"
            )
        self.by_surface = by_surface
        self.trie = ByteTrie(by_surface.values())


class SurfaceVocabulary:
    """Expose one tokenizer vocabulary through the common graph token type."""

    def __init__(self, vocabulary: TokenizerVocabulary):
        self.vocabularies = (vocabulary,)
        self.by_surface = {
            surface: AlignedToken(surface, (token_id,))
            for surface, token_id in vocabulary.surface_to_id.items()
        }
        self.trie = ByteTrie(self.by_surface.values())
