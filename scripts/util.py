"""128-bit word helpers and an optional progress bar."""

from __future__ import annotations

from typing import Iterable

WORD_BITS = 128
_MASK128 = (1 << WORD_BITS) - 1


def word_from_hex_pair(low64: int, high64: int) -> int:
    if not (0 <= low64 < (1 << 64)):
        raise ValueError(f"low64 out of range: {low64:#x}")
    if not (0 <= high64 < (1 << 64)):
        raise ValueError(f"high64 out of range: {high64:#x}")
    return (high64 << 64) | low64


def word_to_hex_pair(word_int: int) -> tuple[int, int]:
    """Returns ``(low64, high64)``."""
    if not (0 <= word_int <= _MASK128):
        raise ValueError(f"word_int out of range: {word_int:#x}")
    return word_int & ((1 << 64) - 1), word_int >> 64


def extract_field(word_int: int, offset: int, width: int) -> int:
    if offset < 0 or width <= 0 or offset + width > WORD_BITS:
        raise ValueError(f"invalid field (offset={offset}, width={width})")
    return (word_int >> offset) & ((1 << width) - 1)


try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


class _NullBar:
    """Stand-in for tqdm when it is missing: iterates and ignores everything else."""

    def __init__(self, iterable: Iterable | None) -> None:
        self._it = iterable if iterable is not None else []

    def __iter__(self):
        return iter(self._it)

    def update(self, n: int = 1) -> None: ...
    def set_postfix(self, *a, **k) -> None: ...
    def set_description(self, *a, **k) -> None: ...
    def close(self) -> None: ...


def track(iterable: Iterable | None = None, *, total: int | None = None,
          desc: str | None = None, unit: str = "it", disable: bool = False):
    """A tqdm progress bar, or a no-op if tqdm is not installed."""
    if _tqdm is None or disable:
        return _NullBar(iterable)
    return _tqdm(iterable, total=total, desc=desc, unit=unit)
