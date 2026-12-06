"""Interpreter for the operand grammar in ``grammar.yaml``."""
from __future__ import annotations

import re
from dataclasses import dataclass, field as _field
from pathlib import Path

import yaml

RZ = 255  # zero register
PT = 7    # true predicate

_GRAMMAR_PATH = Path(__file__).with_name("grammar.yaml")


@dataclass(frozen=True)
class ParsedOperand:
    kind: str
    raw: str
    values: dict[str, int] = _field(default_factory=dict)
    supported: bool = True
    reason: str = ""
    meta: dict[str, str] = _field(default_factory=dict)
    symbols: dict[str, str] = _field(default_factory=dict)


def _parse_reg(s: str) -> int:
    return RZ if s == "Z" else int(s)


def _parse_pred(s: str) -> int:
    return PT if s == "T" else int(s)


_PARSE = {
    "reg": _parse_reg,
    "pred": _parse_pred,
    "hex": lambda s: int(s, 16),
    "int": int,
    "offset": lambda s: int(s, 16),
}


def _fmt(value: int, fmt: str) -> str:
    if fmt == "reg":
        return "Z" if value == RZ else str(value)
    if fmt == "pred":
        return "T" if value == PT else str(value)
    if fmt == "hex":
        return f"0x{value:x}"
    if fmt == "offset":
        if value == 0:
            return ""
        return f"+-0x{-value:x}" if value < 0 else f"+0x{value:x}"
    return str(value)


@dataclass
class _Rule:
    kind: str
    regex: re.Pattern
    decorations: list[dict]
    fields: dict
    symbols: dict
    meta: dict
    render: str | None
    special: str | None


class Grammar:
    def __init__(self, path: Path = _GRAMMAR_PATH) -> None:
        doc = yaml.safe_load(path.read_text())
        self.decorations = {d["field"]: d for d in doc.get("decorations", [])}
        self.rules: list[_Rule] = []
        self.field_fmt: dict[str, str] = {}   # field name -> fmt, used by render
        for spec in doc["operands"]:
            flags = 0
            for f in spec.get("match_flags", []):
                flags |= getattr(re, f)
            decos = [self.decorations[n] for n in spec.get("decorations", [])]
            for name, fs in spec.get("fields", {}).items():
                if "fmt" in fs:
                    self.field_fmt[name] = fs["fmt"]
            self.rules.append(_Rule(
                kind=spec["kind"], regex=re.compile(spec["match"], flags),
                decorations=decos, fields=spec.get("fields", {}),
                symbols=spec.get("symbols", {}), meta=spec.get("meta", {}),
                render=spec.get("render"), special=spec.get("special")))
        self._by_kind = {r.kind: r for r in self.rules}

    def classify(self, text: str) -> ParsedOperand:
        t = text.strip()
        for rule in self.rules:
            core, flags = self._strip(t, rule.decorations)
            m = rule.regex.match(core)
            if not m:
                continue
            if rule.special == "branch_target":
                off = int(m["off"], 16)
                return ParsedOperand("branch_target", t,
                                     {"reloff_lo": (off >> 4) & 0x3F, "reloff_hi": off >> 10})
            values = dict(flags)
            for name, fs in rule.fields.items():
                values[name] = self._extract(m, fs)
            symbols = {}
            for name, ss in rule.symbols.items():
                v = m.group(ss["group"]) or ""
                if "strip" in ss:
                    v = v.replace(ss["strip"], "")
                if v:
                    symbols[name] = v
            meta = {name: (m.group(ms["group"]) or ms.get("default", ""))
                    for name, ms in rule.meta.items()}
            return ParsedOperand(rule.kind, t, values, meta=meta, symbols=symbols)
        return ParsedOperand("unknown", t, supported=False,
                             reason=f"unrecognized operand {t!r}")

    def _strip(self, t: str, decos: list[dict]) -> tuple[str, dict]:
        flags = {}
        for d in decos:
            name = d["field"]
            w = d.get("around")
            if "prefix" in d and t.startswith(d["prefix"]):
                flags[name], t = 1, t[len(d["prefix"]):]
            elif w and t.startswith(w) and (close := t.find(w, len(w))) != -1:
                # |CORE|TAIL -> CORE+TAIL (e.g. |R5|.reuse keeps the .reuse suffix)
                flags[name], t = 1, t[len(w):close] + t[close + len(w):]
            else:
                flags[name] = 0
        return t, flags

    @staticmethod
    def _extract(m: re.Match, fs: dict) -> int:
        g = m.group(fs["group"]) if fs.get("group") else None
        if fs.get("flag"):
            return int(g is not None)
        if "contains" in fs:
            return int(fs["contains"] in (g or ""))
        if g is None or g == "":
            return fs.get("default", 0)
        return _PARSE[fs["fmt"]](g)

    def render(self, kind: str, values: dict[str, int], meta: dict | None = None,
               symbols: dict | None = None) -> str:
        meta, symbols = meta or {}, symbols or {}
        rule = self._by_kind[kind]
        if rule.special == "branch_target":
            off = values["reloff_hi"] * 0x400 + values["reloff_lo"] * 0x10
            return f"`-0x{-off:x}`" if off < 0 else f"`0x{off:x}`"
        if rule.render in (None, "codec", "special"):
            raise ValueError(f"kind {kind!r} is not rendered by the grammar")
        return self._fill(rule.render, values, meta, symbols)

    def _fill(self, tmpl: str, values: dict, meta: dict, symbols: dict) -> str:
        out, i, n = [], 0, len(tmpl)
        while i < n:
            c = tmpl[i]
            if c != "{":
                out.append(c)
                i += 1
                continue
            depth, j = 1, i + 1
            while j < n and depth:
                depth += (tmpl[j] == "{") - (tmpl[j] == "}")
                j += 1
            out.append(self._token(tmpl[i + 1:j - 1], values, meta, symbols))
            i = j
        return "".join(out)

    def _token(self, tok: str, values: dict, meta: dict, symbols: dict) -> str:
        if tok.endswith(":sym"):
            return symbols.get(tok[:-4], "")
        if "?" in tok:
            cond, rest = tok.split("?", 1)
            yes, no = self._split_top(rest)
            if "=" in cond:
                name, want = cond.split("=", 1)
                ok = values.get(name) == int(want)
            else:
                ok = bool(values.get(cond) or meta.get(cond))
            return self._fill(yes if ok else no, values, meta, symbols)
        if tok in self.field_fmt:
            return _fmt(values[tok], self.field_fmt[tok])
        if tok in values:
            return str(values[tok])
        return meta.get(tok, "")

    @staticmethod
    def _split_top(rest: str) -> tuple[str, str]:
        """Split ``A:B`` on the top-level ':' (ignoring ':' inside nested braces)."""
        depth = 0
        for i, c in enumerate(rest):
            depth += (c == "{") - (c == "}")
            if c == ":" and depth == 0:
                return rest[:i], rest[i + 1:]
        return rest, ""
