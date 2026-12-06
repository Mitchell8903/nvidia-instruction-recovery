"""Generate Ghidra SLEIGH specs from the recovered tables."""

from __future__ import annotations

import glob
import json
from collections.abc import Iterable
from pathlib import Path

NTOK = 4   # four 32-bit tokens = 128 bits
TOKW = 32
GUARD_SLOT = -1   # pseudo-slot of the @P guard in the tables

# Must agree with nvidiasass.SassLanguages, which builds the same language ids.
PROCESSOR = "NVIDIA_SASS"
WORD_BITS = 128
LDEFS_NAME = f"{PROCESSOR}.ldefs"
# shared by every variant
PSPEC_NAME = "nvidia_sass.pspec"
CSPEC_NAME = "nvidia_sass.cspec"

# Generation names by lowest SM version, for the language picker description.
_GENERATIONS = ((100, "Blackwell"), (90, "Hopper"), (89, "Ada Lovelace"),
                (80, "Ampere"), (75, "Turing"), (70, "Volta"))

# Mnemonics that jump to their branch_target. BSSY etc. only record it and fall through.
_GOTO_BRANCH_BASES = {"BRA", "JMP", "BRX", "BRXU"}


def _runs(mask: int, width: int = 32) -> list[tuple[int, int]]:
    runs, b = [], 0
    while b < width:
        if (mask >> b) & 1:
            lo = b
            while b < width and (mask >> b) & 1:
                b += 1
            runs.append((lo, b - 1))
        else:
            b += 1
    return runs


class Gen:
    def __init__(self) -> None:
        self.tok_fields: list[dict[str, tuple[int, int]]] = [dict() for _ in range(NTOK)]
        self.reg_fields: list[str] = []
        self.ureg_fields: list[str] = []
        self.pred_fields: list[str] = []
        self.upred_fields: list[str] = []
        self.barrier_fields: list[str] = []
        self.sreg_attach: list[tuple[str, dict]] = []
        self.signed_fields: set[str] = set()
        self.constructors: list[tuple[str, str]] = []   # (mnemonic, constructor line)
        self.subtables: dict[tuple, str] = {}           # placement key -> subtable name
        self.subtable_lines: list[str] = []
        self.skipped = 0
        self._fc = 0
        self._branch_action: str | None = None
        self._branch_fields: tuple[str, str] | None = None   # (reloff_lo, reloff_hi) field names

    def add_field(self, name: str, k: int, llo: int, lhi: int) -> None:
        self.tok_fields[k].setdefault(name, (llo, lhi))

    def _opcode_pattern(self, fid: str, mask: int, val: int, pat: list[list[str]]) -> None:
        """Add the opcode template ``(mask, val)`` as constraints, per token."""
        tokmask = (1 << TOKW) - 1
        for k in range(NTOK):
            base = k * TOKW
            submask = (mask >> base) & tokmask
            subval = (val >> base) & tokmask
            for llo, lhi in _runs(submask, TOKW):
                for a in range(llo, lhi + 1, 32):
                    b = min(a + 31, lhi)
                    fn = f"{fid}_op{k}_{a}"
                    self.add_field(fn, k, a, b)
                    pat[k].append(f"{fn}=0x{(subval >> a) & ((1 << (b - a + 1)) - 1):x}")

    def field_low(self, base: str, off: int, width: int, pat: list[list[str]]) -> str:
        """Define a field and return the name of its displayed low piece."""
        lo, hi = off, off + width - 1
        low_name = None
        for k in range(lo // TOKW, hi // TOKW + 1):
            b = k * TOKW
            llo, lhi = max(lo, b) - b, min(hi, b + TOKW - 1) - b
            fn = f"{base}_t{k}"
            self.add_field(fn, k, llo, lhi)
            pat[k].append(fn)
            if low_name is None:
                low_name = fn
        return low_name

    def _subtable(self, key: tuple, prefix: str, k: int, llo: int, lhi: int,
                  signed: bool, lines_fn=None) -> str:
        """Subtable for a field placement, shared by all forms with that placement."""
        if key in self.subtables:
            return self.subtables[key]
        name = f"{prefix}{len(self.subtables)}"
        fld = name.lower()
        self.add_field(fld, k, llo, lhi)
        if signed:
            self.signed_fields.add(fld)
        self.subtables[key] = name
        self.subtable_lines.extend(lines_fn(name, fld) if lines_fn else [
            f"{name}: is {fld}=0 {{ }}",              # no displacement: print nothing
            f'{name}: "+"^{fld} is {fld} {{ }}',      # "+0x10" (signed: "+-0x10")
        ])
        return name

    def _optional(self, slot: dict, by: dict, pat: list[list[str]], name: str,
                  const_text) -> str | None:
        """Display text for a memory operand's displacement or swizzle."""
        j = slot["index"]
        f = by.get((j, name))
        if f is None:                       # constant: from const_fields or meta
            return const_text(slot)
        lo, hi = f["offset"], f["offset"] + f["width"] - 1
        if lo // TOKW != hi // TOKW:
            return None                     # split field: would print truncated
        k = lo // TOKW
        llo, lhi = lo - k * TOKW, hi - k * TOKW
        if name == "mem_off":
            sym = self._subtable((k, llo, lhi, bool(f["signed"]), "off"),
                                 "MOFF", k, llo, lhi, bool(f["signed"]))
        else:
            enum = {int(c): s for c, s in (f.get("enum") or {}).items()}
            key = (k, llo, lhi, tuple(sorted(enum.items())))
            sym = self._subtable(
                key, "MSWZ", k, llo, lhi, False,
                lines_fn=lambda nm, fl: _enum_subtable_lines(nm, fl, lhi - llo + 1, enum))
        pat[k].append(sym)
        return sym

    def build(self, form: dict) -> None:
        # Constant operands render verbatim; a varying one we cannot model skips the form.
        fid = f"i{self._fc}"
        self._fc += 1
        by = {(f["slot"], f["name"]): f for f in form["fields"]}
        tmask = int(form["opcode"]["template_mask"], 16)
        tval = int(form["opcode"]["template_value"], 16)

        # one pattern group per token: joined with ';', pieces within with '&'
        pat: list[list[str]] = [[] for _ in range(NTOK)]
        self._opcode_pattern(fid, tmask, tval, pat)
        pat[NTOK - 1].append("tend")  # force all four tokens

        disp: list[str] = []
        self._branch_action = None
        self._branch_fields = None
        for slot in form["slots"]:
            if slot["fixed_raw"] is not None:
                disp.append(_quote(slot["fixed_raw"]))
                continue
            piece = self._slot(fid, slot, by, pat)
            if piece is None:
                self.skipped += 1
                return
            disp.append(piece)

        # Branches display their target via a disassembly action; jumps also get a
        # guarded computed goto so Ghidra sees the CFG edge.
        mnem = form["mnemonic"]
        body = "{ }"
        if self._branch_fields is not None and mnem.split(".")[0] in _GOTO_BRANCH_BASES:
            body = self._branch_body(fid, form, pat)
        groups = [" & ".join(pat[k]) if pat[k] else f"t{k}pad" for k in range(NTOK)]
        display = mnem if not disp else f"{mnem} " + ", ".join(disp)
        action = f" [ {self._branch_action} ]" if self._branch_action else ""
        self.constructors.append(
            (mnem, f":{display} is {' ; '.join(groups)}{action} {body}   # {form['form_id']}"))

    def _branch_body(self, fid: str, form: dict, pat: list[list[str]]) -> str:
        """P-code for a guarded ``goto [target]``."""
        lo_f, hi_f = self._branch_fields
        tgt = f"local tgt:8 = inst_next + {hi_f} * 0x400 + {lo_f} * 0x10;"
        gconst = form["guard"].get("const_fields", {})

        def guard_field(name: str) -> dict | None:
            return next((f for f in form["fields"]
                         if f["slot"] == GUARD_SLOT and f["name"] == name), None)

        pf = guard_field("pred")
        if pf is not None:
            pn = self.field_low(f"{fid}_gpred", pf["offset"], pf["width"], pat)
            self.pred_fields.append(pn)
            predsrc = pn
        else:                                         # constant; PT (7) is always true
            k = gconst.get("pred", 7)
            predsrc = "1" if k == 7 else f"P{k}"

        nf = guard_field("negate")
        if nf is not None:
            nn = self.field_low(f"{fid}_gneg", nf["offset"], nf["width"], pat)
            negsrc = nn
        else:
            negsrc = str(gconst.get("negate", 0))

        if predsrc == "1" and negsrc == "0":          # unpredicated
            return f"{{ {tgt} goto [tgt]; }}"
        return (f"{{ {tgt} local p:1 = {predsrc}; local n:1 = {negsrc}; "
                f"local c:1 = (p != 0) ^ (n != 0); "
                f"if (c == 0) goto <fall>; goto [tgt]; <fall> }}")

    def _slot(self, fid, slot, by, pat) -> str | None:
        j, kind, const = slot["index"], slot["kind"], slot.get("const_fields", {})

        def var(name):
            f = by.get((j, name))
            if f is None:
                return None
            fn = self.field_low(f"{fid}_s{j}_{name}", f["offset"], f["width"], pat)
            return fn, f

        def num(name):
            g = var(name)
            if g is not None:
                return g[0]
            return f'"0x{const[name]:x}"' if name in const else None

        def anchor(name, regset):
            """A register/predicate operand: its attached field, or the constant name."""
            g = var(name)
            if g is not None:
                regset.append(g[0])
                return g[0]
            return f'"{_reg_literal(name, const[name])}"' if name in const else None

        def displacement():
            """The `+0xNN` displacement of a memory operand."""
            return self._optional(slot, by, pat, "mem_off",
                                  lambda s: _quote(_offset_text(const["mem_off"]))
                                  if const.get("mem_off") else "")

        def swizzle():
            """The address register's `.64` / `.X4` suffix (meta if constant, else enum)."""
            return self._optional(slot, by, pat, "mem_swz",
                                  lambda s: _quote(s["meta"]["sym:mem_swz"])
                                  if s["meta"].get("sym:mem_swz") else "")

        if kind in ("reg", "mem_reg"):
            return anchor("reg" if kind == "reg" else "mem_reg", self.reg_fields)
        if kind in ("ureg", "mem_ureg"):
            return anchor("ureg" if kind == "ureg" else "mem_ureg", self.ureg_fields)
        if kind in ("pred", "upred"):
            return anchor(kind, self.pred_fields if kind == "pred" else self.upred_fields)
        if kind == "imm":
            g = var("imm")
            return g[0] if g else None
        if kind == "branch_target":
            # target = inst_next + signext(hi)*0x400 + lo*0x10
            lo, hi = var("reloff_lo"), var("reloff_hi")
            if lo is None or hi is None:
                return None
            self.signed_fields.add(hi[0])
            self._branch_action = f"reltgt = inst_next + {hi[0]} * 0x400 + {lo[0]} * 0x10;"
            self._branch_fields = (lo[0], hi[0])
            return "reltgt"
        if kind == "barrier":
            g = var("barrier")
            if g is None:
                return f'"B{const["barrier"]}"' if "barrier" in const else None
            self.barrier_fields.append(g[0])
            return g[0]
        if kind == "sreg":
            g = var("sreg")
            if g is None:
                return None
            self.sreg_attach.append((g[0], g[1].get("enum") or {}))
            return g[0]
        if kind == "cbank":
            b, o = num("bank"), num("offset")
            return f'"c["^{b}^"]["^{o}^"]"' if b and o else None
        if kind in ("cbank_r", "cbank_ur"):
            # c[bank][R|UR (+off)?]
            b = num("bank")
            regname = "mem_reg" if kind == "cbank_r" else "mem_ureg"
            g = anchor(regname, self.reg_fields if kind == "cbank_r" else self.ureg_fields)
            off = displacement()
            if b is None or g is None or off is None:
                return None
            return _cat('"c["', b, '"]["', g, off, '"]"')
        if kind in ("mem_desc", "mem_r"):
            # desc[URu][Rr.64+0xNN] / [Rr.X4+0xNN]
            g = anchor("mem_reg", self.reg_fields)
            swz, off = swizzle(), displacement()
            if g is None or swz is None or off is None:
                return None
            if kind == "mem_r":
                return _cat('"["', g, swz, off, '"]"')
            size = slot["meta"].get("mem_size")
            u = anchor("mem_ureg", self.ureg_fields)
            if u is None:
                return None
            return _cat('"desc["', u, '"]["', g,
                        _quote(f".{size}") if size else "", swz, off, '"]"')
        if kind == "mem_imm":
            # [0x490]: absolute shared-memory address, always printed
            a = num("mem_addr")
            return _cat('"["', a, '"]"') if a else None
        if kind == "mem_ur":
            # [R+UR+off]
            r = anchor("mem_reg", self.reg_fields)
            u = anchor("mem_ureg", self.ureg_fields)
            swz, off = swizzle(), displacement()
            if r is None or u is None or swz is None or off is None:
                return None
            return _cat('"["', r, swz, '"+"', u, off, '"]"')
        return None

    def render(self, n_forms: int, sm: str) -> str:
        L: list[str] = []
        p = L.append
        p(f"# GENERATED by `python -m scripts.cli sleigh --sm {sm}` from tables/{sm}"
          " -- do not edit by hand.")
        p(f"# Ghidra language {language_id(sm)} ({sm_description(sm)}).")
        p("# Disassembly-only (no recovered semantics): constructors have empty p-code,")
        p("# except BRA-family branches, which emit a guarded goto so the listing gets CFG edges.")
        p("define endian=little;")
        p("define alignment=16;")
        p("define space ram      type=ram_space      size=8  default;")
        p("define space register type=register_space size=4;")
        p("")
        p(f"define register offset=0x0000 size=4 [ {_names('R', 256, 255, 'RZ')} ];")
        p(f"define register offset=0x1000 size=4 [ {_names('UR', 256, 255, 'URZ')} ];")
        p("define register offset=0x2000 size=1 [ P0 P1 P2 P3 P4 P5 P6 PT ];")
        p("define register offset=0x2008 size=1 [ UP0 UP1 UP2 UP3 UP4 UP5 UP6 UPT ];")
        p("define register offset=0x2010 size=1 [ " + " ".join(f"B{i}" for i in range(16)) + " ];")
        p("define register offset=0x3000 size=8 [ PC ];")
        p("")
        for k in range(NTOK):
            p(f"define token t{k}({TOKW})")
            for name, (llo, lhi) in self.tok_fields[k].items():
                signed = " signed" if name in self.signed_fields else ""
                p(f"    {name} = ({llo},{lhi}){signed}")
            # t{k}pad fills unconstrained tokens and tend anchors the last one,
            # so every constructor is 16 bytes long.
            p(f"    t{k}pad = (0,{TOKW - 1})")
            if k == NTOK - 1:
                p("    tend = (0,0)")
            p(";")
        p("")
        if self.reg_fields:
            p(f"attach variables [ {' '.join(self.reg_fields)} ] [ {_names('R', 256, 255, 'RZ')} ];")
        if self.ureg_fields:
            p(f"attach variables [ {' '.join(self.ureg_fields)} ] [ {_names('UR', 256, 255, 'URZ')} ];")
        if self.pred_fields:
            p(f"attach variables [ {' '.join(self.pred_fields)} ] [ P0 P1 P2 P3 P4 P5 P6 PT ];")
        if self.upred_fields:
            p(f"attach variables [ {' '.join(self.upred_fields)} ] [ UP0 UP1 UP2 UP3 UP4 UP5 UP6 UPT ];")
        if self.barrier_fields:
            p(f"attach variables [ {' '.join(self.barrier_fields)} ] [ {' '.join(f'B{i}' for i in range(16))} ];")
        for fn, enum in self.sreg_attach:
            width = self.tok_fields[_tokof(self, fn)][fn]
            p(f"attach names [ {fn} ] [ {_enum_names(enum, width[1]-width[0]+1)} ];")
        p("")
        if self.subtable_lines:
            p(f"# --- {len(self.subtables)} operand subtables: the value-dependent part of a"
              " memory operand's")
            p("# text (byte displacement, address-register swizzle), which a constructor's"
              " fixed")
            p("# display string cannot express. Shared by every form with the same field"
              " placement.")
            for line in self.subtable_lines:
                p(line)
            p("")
        p(f"# --- {len(self.constructors)} constructors ({self.skipped} of {n_forms} forms skipped) ---")
        # Keep table order: SLEIGH breaks ties between overlapping patterns by order.
        prev, seen = None, set()
        for mnem, line in self.constructors:
            fam = mnem.split(".")[0]
            if fam != prev:
                tag = f"{fam} (cont.)" if fam in seen else fam
                p(f"\n# ===================== {tag} =====================")
                prev = fam
                seen.add(fam)
            p(line)
        p("")
        # Catch-all: unmatched words decode as one UNK instead of 16 undefined bytes.
        unk_pat = " ; ".join(f"t{k}pad" for k in range(NTOK))
        p(f':UNK t0pad is {unk_pat} {{ }}')
        p("")
        return "\n".join(L)


def _tokof(gen: Gen, fn: str) -> int:
    for k in range(NTOK):
        if fn in gen.tok_fields[k]:
            return k
    raise KeyError(fn)


_REG_NAMING = {
    "reg": ("R", "RZ", 255), "mem_reg": ("R", "RZ", 255),
    "ureg": ("UR", "URZ", 255), "mem_ureg": ("UR", "URZ", 255),
    "pred": ("P", "PT", 7), "upred": ("UP", "UPT", 7),
}


def _reg_literal(value_name: str, value: int) -> str:
    """Name of a constant register/predicate (RZ, R5, PT, P3, ...)."""
    prefix, zero_name, zero_val = _REG_NAMING[value_name]
    return zero_name if value == zero_val else f"{prefix}{value}"


def _quote(text: str) -> str:
    return '"' + text.replace('"', "") + '"'


def _cat(*pieces: str) -> str:
    """Join display pieces with SLEIGH's `^`, skipping empty ones."""
    return "^".join(p for p in pieces if p)


def _offset_text(value: int) -> str:
    """A constant displacement as nvdisasm prints it: `+0x10`, `+-0x10`."""
    return f"+-0x{-value:x}" if value < 0 else f"+0x{value:x}"


def _enum_subtable_lines(name: str, fld: str, width: int, enum: dict[int, str]) -> list[str]:
    """One constructor per code of an enum field."""
    lines = []
    for code in range(1 << width):
        sym = enum.get(code, "_")
        lines.append(f"{name}: {_quote(sym) if sym else ''} is {fld}={code} {{ }}")
    return lines


def _names(prefix: str, n: int, zero_idx: int, zero_name: str) -> str:
    names = [f"{prefix}{i}" for i in range(n)]
    names[zero_idx] = zero_name
    return " ".join(names)


def _enum_names(code2sym: dict, width_bits: int) -> str:
    size = 1 << width_bits
    names = ["_"] * size
    for c, s in code2sym.items():
        ci = int(c)
        if ci < size:
            names[ci] = f'"{s}"'
    return " ".join(names)


def sm_number(sm: str) -> int:
    """``"sm_120"`` -> ``120``; ValueError otherwise."""
    if not sm.startswith("sm_") or not sm[3:].isdigit():
        raise ValueError(f"not an SM version: {sm!r} (expected e.g. sm_120)")
    return int(sm[3:])


def language_id(sm: str) -> str:
    """The Ghidra LanguageID for an arch's variant of the shared processor."""
    return f"{PROCESSOR}:LE:{WORD_BITS}:{sm}"


def sm_description(sm: str) -> str:
    """E.g. ``"sm_120, Blackwell"``; unknown generations are left unnamed."""
    n = sm_number(sm)
    gen = next((name for lo, name in _GENERATIONS if n >= lo), None)
    return f"{sm}, {gen}" if gen else sm


def generate_ldefs(sms: Iterable[str]) -> str:
    """The ``.ldefs`` with one variant per SM, oldest first."""
    # No "--" in the XML comment: XML forbids it and Ghidra validates this file.
    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         "<!-- GENERATED by `python -m scripts.cli sleigh`. Do not edit by hand.",
         "     One variant per recovered SM version; each is an independently",
         "     recovered encoding, sharing only the register model and this file. -->",
         "<language_definitions>"]
    for sm in sorted(set(sms), key=sm_number):
        L += [f'  <language processor="{PROCESSOR}"',
              '            endian="little"',
              f'            size="{WORD_BITS}"',
              f'            variant="{sm}"',
              '            version="1.0"',
              f'            slafile="{sm}.sla"',
              f'            processorspec="{PSPEC_NAME}"',
              f'            id="{language_id(sm)}">',
              f"    <description>NVIDIA SASS ({sm_description(sm)}), disassembly-only.",
              "      Encodings recovered by the nvidia-instruction-recovery pipeline; no p-code",
              "      semantics.</description>",
              f'    <compiler name="default" spec="{CSPEC_NAME}" id="default"/>',
              "  </language>"]
    L += ["</language_definitions>", ""]
    return "\n".join(L)


def generate(tables_dir: Path, sm: str) -> tuple[str, int, int, int]:
    """Generate one arch's ``.slaspec``; returns the text and form counts."""
    forms = [json.loads(Path(p).read_text())
             for p in sorted(glob.glob(str(tables_dir / "*.json")))
             if not p.endswith("_coverage.json")]
    gen = Gen()
    for form in forms:
        gen.build(form)
    return gen.render(len(forms), sm), len(forms), len(gen.constructors), gen.skipped
