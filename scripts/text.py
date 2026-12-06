"""SASS instruction text: parser, operand classification and immediate codecs."""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass

from scripts.grammar import Grammar, ParsedOperand, PT

_GRAMMAR = Grammar()

# Upper bounds on each sub-field's width for the solver; the corpus decides the rest.
FIELD_MAX_WIDTH: dict[str, int] = {
    "reg": 8, "ureg": 8, "pred": 3, "upred": 3, "bank": 6, "offset": 24, "imm": 64,
    "neg": 1, "reuse": 1, "not": 1, "abs": 1, "bnot": 1,
    "mem_reg": 8, "mem_ureg": 8, "mem_off": 32, "barrier": 4,
    "sreg": 9, "swz": 4,
    # Branch offset in 16-byte units, split into a fixed low 6 bits and a signed high part.
    "reloff_lo": 6, "reloff_hi": 20,
}

# Fields with an ISA-fixed width, so held-out instructions with larger indices than
# the corpus showed still match.
FIXED_WIDTH: dict[str, int] = {
    "reg": 8, "ureg": 8, "mem_reg": 8, "mem_ureg": 8, "pred": 3, "upred": 3,
    "neg": 1, "reuse": 1, "not": 1, "abs": 1, "bnot": 1, "barrier": 4,
    "reloff_lo": 6,
}


def classify(text: str) -> ParsedOperand:
    """Classify one operand. Unmatched operands get a reason the coverage report uses."""
    p = _GRAMMAR.classify(text)
    if p.kind == "unknown":
        t = text.strip()
        if t.startswith("`"):
            # A relative target (`0x1140`) is handled by the grammar; an unclosed
            # backtick names a link-time symbol, which is not in the word at all.
            symbolic = not t.endswith("`")
            return ParsedOperand("label", t, supported=False,
                                 reason=("symbolic target (name not in the word)"
                                         if symbolic else "branch target/label"))
        if t.startswith("desc[") or t.startswith("["):
            return ParsedOperand("memory", t, supported=False, reason="memory descriptor")
    return p


_SPECIAL_F32 = {"+INF": 0x7F800000, "-INF": 0xFF800000, "+QNAN": 0x7FC00000, "-QNAN": 0xFFC00000}
_SPECIAL_F16 = {"+INF": 0x7C00, "-INF": 0xFC00, "+QNAN": 0x7E00, "-QNAN": 0xFE00}
_SPECIAL_F64HI = {"+INF": 0x7FF00000, "-INF": 0xFFF00000, "+QNAN": 0x7FF80000, "-QNAN": 0xFFF80000}


def imm_int(raw: str) -> int | None:
    try:
        return int(raw, 16) if raw.lower().lstrip("-").startswith("0x") else int(raw)
    except ValueError:
        return None


def _float_str(f: float, sign_bit: int) -> str:
    """Format a float the way nvdisasm does."""
    if math.isinf(f):
        return "+INF" if f > 0 else "-INF"
    if math.isnan(f):
        return "-QNAN" if sign_bit else "+QNAN"
    if f == int(f):
        return str(int(f)) if abs(f) < 2 ** 31 else "%.20e" % f
    return "%.20g" % f


def f32_bits(raw: str) -> int | None:
    if raw in _SPECIAL_F32:
        return _SPECIAL_F32[raw]
    try:
        return struct.unpack("<I", struct.pack("<f", float(raw)))[0]
    except (ValueError, OverflowError):
        return None


def render_f32(bits: int) -> str:
    b = bits & 0xFFFFFFFF
    return _float_str(struct.unpack("<f", struct.pack("<I", b))[0], b >> 31)


def f16_bits(raw: str) -> int | None:
    if raw in _SPECIAL_F16:
        return _SPECIAL_F16[raw]
    try:
        return struct.unpack("<H", struct.pack("<e", float(raw)))[0]
    except (ValueError, OverflowError):
        return None


def render_f16(bits: int) -> str:
    b = bits & 0xFFFF
    return _float_str(struct.unpack("<e", struct.pack("<H", b))[0], b >> 15)


def f64hi_bits(raw: str) -> int | None:
    """High 32 bits of a double immediate (low 32 are implicitly zero)."""
    if raw in _SPECIAL_F64HI:
        return _SPECIAL_F64HI[raw]
    try:
        full = struct.unpack("<Q", struct.pack("<d", float(raw)))[0]
    except (ValueError, OverflowError):
        return None
    return None if full & 0xFFFFFFFF else full >> 32


def render_f64hi(bits: int) -> str:
    d = struct.unpack("<d", struct.pack("<Q", (bits & 0xFFFFFFFF) << 32))[0]
    return _float_str(d, bits >> 31)


# codec name -> (parse fn, render fn, solver width cap)
IMM_CODECS: dict[str, tuple] = {
    "hex": (imm_int, lambda v: (f"-0x{-v:x}" if v < 0 else f"0x{v:x}"), 64),
    "dec": (imm_int, str, 64),
    "f32": (f32_bits, render_f32, 32),
    "f16": (f16_bits, render_f16, 16),
    "f64hi": (f64hi_bits, render_f64hi, 32),
}


def imm_bits(raw: str, base: str) -> int | None:
    return IMM_CODECS[base][0](raw)


def imm_text(value: int, base: str) -> str:
    return IMM_CODECS[base][1](value)


def render(kind: str, values: dict[str, int], meta: dict[str, str] | None = None,
           symbols: dict[str, str] | None = None) -> str:
    """Inverse of :func:`classify` (immediates excepted)."""
    return _GRAMMAR.render(kind, values, meta or {}, symbols if symbols is not None else (meta or {}))


SUPPORTED_KINDS = frozenset(rule.kind for rule in _GRAMMAR.rules)


_GUARD = re.compile(r"^@(?P<not>!)?(?P<uni>U)?P(?P<idx>T|\d+)$")


@dataclass(frozen=True)
class Guard:
    """Predicate guard; implicitly ``@PT``. ``uniform`` means ``@UP`` rather than ``@P``."""

    pred: int
    negate: int
    uniform: bool = False

    @property
    def is_default(self) -> bool:
        # nvdisasm omits @PT/@UPT but writes @!PT/@!UPT.
        return self.pred == PT and not self.negate

    def render(self) -> str:
        if self.is_default:
            return ""
        reg = "UP" if self.uniform else "P"
        return f"@{'!' if self.negate else ''}{reg}{'T' if self.pred == PT else self.pred} "


DEFAULT_GUARD = Guard(PT, 0)


@dataclass(frozen=True)
class ParsedInstruction:
    guard: Guard
    mnemonic: str                     # with modifiers, e.g. "IMAD.WIDE.U32"
    operands: tuple[ParsedOperand, ...]

    @property
    def signature(self) -> tuple[str, tuple[str, ...]]:
        """Form key: mnemonic plus the kind of each operand."""
        return (self.mnemonic, tuple(op.kind for op in self.operands))


def _split_operands(text: str) -> list[str]:
    """Split on commas outside () and []."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse(asm: str) -> ParsedInstruction:
    """Parse one normalized assembly line (no address/hex, no trailing ';')."""
    s = asm.strip()
    guard = DEFAULT_GUARD

    tokens = s.split(" ", 1)
    if g := _GUARD.match(tokens[0]):
        guard = Guard(pred=(PT if g["idx"] == "T" else int(g["idx"])),
                      negate=int(bool(g["not"])), uniform=bool(g["uni"]))
        s = tokens[1] if len(tokens) > 1 else ""

    head = s.split(" ", 1)
    mnemonic = head[0]
    operand_text = head[1].strip() if len(head) > 1 else ""
    operands = tuple(classify(o) for o in _split_operands(operand_text)) if operand_text else ()
    return ParsedInstruction(guard=guard, mnemonic=mnemonic, operands=operands)
