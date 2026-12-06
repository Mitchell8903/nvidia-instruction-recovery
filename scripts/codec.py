"""Table-driven assembler/disassembler and the round-trip check."""

from __future__ import annotations

import json
from dataclasses import dataclass, field as _field
from pathlib import Path

from scripts.records import Corpus
from scripts.text import PT, Guard, imm_bits, imm_text, parse, render as render_operand
from scripts.util import extract_field, track

GUARD_SLOT = -1
_SPECIAL_SPACED = {"+INF", "-INF", "+QNAN", "-QNAN"}


def _extract(word: int, f: dict) -> int:
    v = extract_field(word, f["offset"], f["width"])
    if f.get("signed") and (v >> (f["width"] - 1)) & 1:
        v -= 1 << f["width"]
    return v


def _place(value: int, offset: int, width: int) -> int:
    return (value & ((1 << width) - 1)) << offset


@dataclass(frozen=True)
class FormTable:
    form_id: str
    mnemonic: str
    operand_kinds: tuple[str, ...]
    word_bits: int
    guard_const: dict
    slots: list[dict]
    fields: list[dict]
    template_mask: int
    template_value: int

    @classmethod
    def from_json(cls, obj: dict) -> "FormTable":
        return cls(
            form_id=obj["form_id"], mnemonic=obj["mnemonic"],
            operand_kinds=tuple(obj["operand_kinds"]), word_bits=obj["word_bits"],
            guard_const=obj["guard"].get("const_fields", {}),
            slots=obj["slots"], fields=obj["fields"],
            template_mask=int(obj["opcode"]["template_mask"], 16),
            template_value=int(obj["opcode"]["template_value"], 16),
        )

    def field_mask(self) -> int:
        mask = 0
        for f in self.fields:
            mask |= ((1 << f["width"]) - 1) << f["offset"]
        return mask

    def modeled_mask(self) -> int:
        return self.template_mask | self.field_mask()

    @property
    def template_popcount(self) -> int:
        return bin(self.template_mask).count("1")

    @property
    def modeled_popcount(self) -> int:
        return bin(self.modeled_mask()).count("1")

    def _fields_for(self, slot: int) -> list[dict]:
        return [f for f in self.fields if f["slot"] == slot]

    def matches(self, word: int) -> bool:
        return (word & self.template_mask) == self.template_value

    def disassemble(self, word: int) -> str | None:
        if not self.matches(word):
            return None
        gv = dict(self.guard_const)
        for f in self._fields_for(GUARD_SLOT):
            gv[f["name"]] = _extract(word, f)
        guard = Guard(gv.get("pred", PT), gv.get("negate", 0), bool(gv.get("uniform", 0)))

        parts: list[str] = []
        for slot in self.slots:
            if slot["fixed_raw"] is not None:
                parts.append(slot["fixed_raw"])
                continue
            values = dict(slot.get("const_fields", {}))
            # constant symbols are stored as meta["sym:NAME"]
            rmeta = {k[4:] if k.startswith("sym:") else k: v
                     for k, v in (slot.get("meta") or {}).items()}
            for f in self._fields_for(slot["index"]):
                if f.get("enum") is not None:
                    sym = f["enum"].get(str(_extract(word, f)))
                    if sym is None:
                        return None  # code never seen in training
                    rmeta[f["name"]] = sym
                else:
                    values[f["name"]] = _extract(word, f)
            kind = slot["kind"]
            # nvdisasm omits an optional predicate operand when it is PT.
            if (slot.get("omit_if_pt") and kind in ("pred", "upred")
                    and values.get(kind) == PT and not values.get("not")):
                continue
            if kind == "sreg":
                parts.append(rmeta["sreg"])
            elif kind == "imm":
                parts.append(imm_text(values["imm"], slot.get("imm_base") or "hex"))
            else:
                parts.append(render_operand(kind, values, rmeta))

        text = f"{guard.render()}{self.mnemonic}"
        if parts:
            # nvdisasm puts a space before the comma after +INF/-INF/+QNAN/-QNAN.
            spaced = [p + " " if (p in _SPECIAL_SPACED and i < len(parts) - 1) else p
                      for i, p in enumerate(parts)]
            text += " " + ", ".join(spaced)
        return text

    def assemble(self, asm: str) -> int | None:
        pi = parse(asm)
        if pi.signature != (self.mnemonic, self.operand_kinds):
            return None
        word = self.template_value
        guard_vals = {"pred": pi.guard.pred, "negate": pi.guard.negate,
                      "uniform": int(pi.guard.uniform)}
        imm_base = {s["index"]: s.get("imm_base") for s in self.slots}
        for f in self.fields:
            if f["slot"] == GUARD_SLOT:
                value = guard_vals[f["name"]]
            elif f.get("enum") is not None:
                rev = {s: int(c) for c, s in f["enum"].items()}
                sym = pi.operands[f["slot"]].symbols.get(f["name"], "")
                if sym not in rev:
                    return None
                value = rev[sym]
            elif f["name"] == "imm":
                value = imm_bits(pi.operands[f["slot"]].raw, imm_base[f["slot"]] or "hex")
                if value is None:
                    return None
            else:
                op = pi.operands[f["slot"]]
                if f["name"] not in op.values:
                    return None
                value = op.values[f["name"]]
            word |= _place(value, f["offset"], f["width"])
        return word


@dataclass
class Codec:
    """All forms for one architecture, dispatched by opcode template."""

    forms: list[FormTable]

    @classmethod
    def load_dir(cls, directory: str | Path) -> "Codec":
        forms = [FormTable.from_json(json.loads(p.read_text()))
                 for p in sorted(Path(directory).glob("*.json")) if not p.name.startswith("_")]
        return cls(forms=forms)

    def disassemble(self, word: int) -> str | None:
        # Several templates can match one word; pick the most specific form.
        best_text = None
        best_key = None
        for form in self.forms:
            if not form.matches(word):
                continue
            text = form.disassemble(word)
            if text is None:
                continue
            # Prefer fewer explicit PT operands (nvdisasm omits optional ones), then
            # more pinned opcode bits, fewer operands, more modeled bits. The guard is
            # stripped first so it is not mistaken for the mnemonic.
            body = text.split(" ", 1)[1] if text.startswith("@") and " " in text else text
            ops = body.split(" ", 1)[1].split(", ") if " " in body else []
            n_pt = sum(1 for o in ops if o in ("PT", "!PT", "UPT", "!UPT"))
            key = (-n_pt, form.template_popcount, -len(form.operand_kinds), form.modeled_popcount)
            if best_key is None or key > best_key:
                best_key = key
                best_text = text
        return best_text


@dataclass
class FormResult:
    form_id: str
    checked: int = 0
    disasm_ok: int = 0
    encode_ok: int = 0
    examples_bad: list[tuple[str, str]] = _field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.checked > 0 and self.disasm_ok == self.checked and self.encode_ok == self.checked


@dataclass
class RoundTripReport:
    per_form: dict[str, FormResult]
    unclaimed: int  # corpus instructions with no matching form

    @property
    def total_checked(self) -> int:
        return sum(r.checked for r in self.per_form.values())

    @property
    def all_ok(self) -> bool:
        return all(r.ok for r in self.per_form.values())


def roundtrip(codec: Codec, corpus: Corpus) -> RoundTripReport:
    """Check that every form round-trips text and modeled bits exactly."""
    by_sig = {(f.mnemonic, f.operand_kinds): f for f in codec.forms}
    results = {f.form_id: FormResult(f.form_id) for f in codec.forms}
    unclaimed = 0
    for rec in track(corpus.instructions, desc="round-trip", unit="insn"):
        pi = parse(rec.asm)
        form = by_sig.get((pi.mnemonic, tuple(op.kind for op in pi.operands)))
        if form is None:
            unclaimed += 1
            continue
        res = results[form.form_id]
        res.checked += 1
        got = form.disassemble(rec.word)
        if got == rec.asm:
            res.disasm_ok += 1
        elif len(res.examples_bad) < 3:
            res.examples_bad.append((rec.asm, got or "<no-match>"))
        enc = form.assemble(rec.asm)
        if enc is not None and ((enc ^ rec.word) & form.modeled_mask()) == 0:
            res.encode_ok += 1
    return RoundTripReport(results, unclaimed)
