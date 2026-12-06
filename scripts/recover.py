"""Field localization and the recovery engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field as _field

from scripts.records import Corpus
from scripts.util import WORD_BITS, track
from scripts.text import (
    FIELD_MAX_WIDTH, FIXED_WIDTH, IMM_CODECS, SUPPORTED_KINDS, ParsedInstruction,
    imm_text, parse,
)

GUARD_SLOT = -1


@dataclass(frozen=True)
class FieldLocation:
    name: str
    offset: int
    offset_unique: bool
    feasible_widths: tuple[int, ...]
    signed: bool = False

    @property
    def min_width(self) -> int:
        return min(self.feasible_widths)

    @property
    def max_width(self) -> int:
        return max(self.feasible_widths)


def _signed_width(v: int) -> int:
    """Minimal two's-complement width holding ``v`` (includes the sign bit)."""
    if v >= 0:
        return v.bit_length() + 1
    return (-v - 1).bit_length() + 1


def locate_field(
    name: str, observations: list[tuple[int, int]], *,
    max_width: int = 8, require_offset: int | None = None,
) -> FieldLocation | None:
    """Find every ``(offset, width)`` whose bits equal the value in all observations."""
    if not observations:
        raise ValueError("no observations")
    values = [v for _, v in observations]
    signed = any(v < 0 for v in values)
    w_repr = max(1, max(_signed_width(v) if signed else v.bit_length() for v in values))
    if w_repr > max_width:
        return None

    feasible: list[tuple[int, tuple[int, ...]]] = []
    for off in range(0, WORD_BITS - w_repr + 1):
        rem = WORD_BITS - off
        agree = rem
        ok = True
        for word, val in observations:
            x = (word >> off) & ((1 << rem) - 1)
            vtc = val & ((1 << rem) - 1)
            diff = x ^ vtc
            if diff == 0:
                continue
            agree = min(agree, (diff & -diff).bit_length() - 1)
            if agree < w_repr:
                ok = False
                break
        if not ok or agree < w_repr:
            continue
        hi = min(agree, max_width, rem)
        widths = tuple(range(w_repr, hi + 1))
        if widths:
            feasible.append((off, widths))

    if not feasible:
        return None
    if require_offset is not None:
        match = [(o, w) for o, w in feasible if o == require_offset]
        if not match:
            return None
        return FieldLocation(name, match[0][0], True, match[0][1], signed)
    offset, widths = feasible[0]
    return FieldLocation(name, offset, len(feasible) == 1, widths, signed)


def fields_disjoint(locs: list[FieldLocation]) -> bool:
    spans = sorted((loc.offset, loc.offset + loc.max_width) for loc in locs)
    return all(a_hi <= b_lo for (_, a_hi), (b_lo, _) in zip(spans, spans[1:]))


def locate_enum_field(
    observations: list[tuple[int, str]], *, max_width: int = 8,
) -> tuple[int, int, dict[int, str]] | None:
    """Locate a symbolic field whose code maps one-to-one onto the symbol."""
    symbols = {s for _, s in observations}
    if len(symbols) < 2:
        return None
    w_min = max(1, (len(symbols) - 1).bit_length())
    candidates: list[tuple[int, int, dict[int, str]]] = []
    for off in range(WORD_BITS - w_min + 1):
        for width in range(w_min, min(max_width, WORD_BITS - off) + 1):
            mask = (1 << width) - 1
            s2c: dict[str, int] = {}
            c2s: dict[int, str] = {}
            or_c, and_c = 0, mask
            ok = True
            for word, sym in observations:
                code = (word >> off) & mask
                if s2c.setdefault(sym, code) != code or c2s.setdefault(code, sym) != sym:
                    ok = False
                    break
                or_c, and_c = or_c | code, and_c & code
            if not ok:
                if width > w_min:
                    break  # wider windows cannot become consistent again
                continue
            # Every bit must vary; otherwise the window just includes a constant
            # neighbour bit. Keep the smallest all-varying window per offset.
            if (or_c & ~and_c) == mask:
                candidates.append((off, width, dict(c2s)))
                break
    if len({off for off, _, _ in candidates}) != 1:
        return None
    return candidates[0]


@dataclass
class FieldEnc:
    slot: int            # operand index, or GUARD_SLOT for the predicate guard
    name: str
    offset: int
    width: int
    width_confirmed: bool
    feasible_widths: tuple[int, ...]
    signed: bool = False
    enum: dict[int, str] | None = None   # code -> symbol, for enum fields

    def bit_mask(self) -> int:
        return ((1 << self.width) - 1) << self.offset


@dataclass
class SlotEnc:
    index: int
    kind: str
    fixed_raw: str | None
    const_fields: dict[str, int] = _field(default_factory=dict)
    var_fields: list[str] = _field(default_factory=list)
    imm_base: str | None = None          # "hex" or "dec": how an immediate prints
    meta: dict[str, str] = _field(default_factory=dict)  # structural render info (e.g. mem_size)
    omit_if_pt: bool = False             # optional predicate operand: hide when it is PT


@dataclass
class FormEncoding:
    mnemonic: str
    operand_kinds: tuple[str, ...]
    n_samples: int
    guard_const: dict[str, int]
    guard_var: list[str]
    slots: list[SlotEnc]
    fields: list[FieldEnc]
    template_mask: int
    template_value: int
    control_bits: list[int]

    @property
    def form_id(self) -> str:
        kinds = "_".join(self.operand_kinds) if self.operand_kinds else "void"
        return f"{self.mnemonic.replace('.', '-')}__{kinds}"


@dataclass
class SkippedForm:
    mnemonic: str
    operand_kinds: tuple[str, ...]
    n_samples: int
    reason: str


@dataclass
class TemplateCollision:
    """Words of ``shadowed`` that also match ``shadower``'s opcode template."""
    shadowed: tuple[str, tuple[str, ...]]
    shadower: tuple[str, tuple[str, ...]]
    count: int


@dataclass
class RecoveryReport:
    sm_version: str
    toolkit_version: str
    forms: list[FormEncoding]
    skipped: list[SkippedForm]
    parse_errors: list[str]
    collisions: list[TemplateCollision] = _field(default_factory=list)


def _group(corpus: Corpus):
    groups: dict[tuple, list[tuple[int, ParsedInstruction]]] = defaultdict(list)
    errors: list[str] = []
    for rec in corpus.instructions:
        try:
            pi = parse(rec.asm)
        except Exception as e:  # recorded, not silently dropped
            errors.append(f"{rec.asm!r}: {e}")
            continue
        groups[pi.signature].append((rec.word, pi))
    return groups, errors


def _detect_imm(raws: list[str], words: list[int]) -> tuple[str, list[int]] | None:
    """Pick an immediate's codec: integer, f32, f16 or the high half of f64."""
    hexlike = any(r.lower().lstrip("-").startswith("0x") for r in raws)
    order = [("hex" if hexlike else "dec"), "f32", "f16", "f64hi"]
    for base in order:
        parse_fn, _, width = IMM_CODECS[base]
        vals = [parse_fn(r) for r in raws]
        if any(v is None for v in vals):
            continue
        loc = locate_field("imm", list(zip(words, vals)), max_width=width)
        if loc is None or not loc.offset_unique:
            continue
        if all(imm_text(v, base) == r for v, r in zip(vals, raws)):
            return base, vals
    return None


# Decoration flags and the field they sit at a fixed offset from.
_FLAG_ANCHORS = {"neg": ("reg", "ureg"), "abs": ("reg", "ureg"),
                 "reuse": ("reg", "ureg"), "bnot": ("reg", "ureg"),
                 "not": ("pred", "upred")}
_REG_FLAGS = tuple(_FLAG_ANCHORS)
_ANCHOR_NAMES = ("reg", "ureg", "pred", "upred")


def _recover_form(signature, samples, priors=None, flag_at=None,
                  guard_at=None) -> FormEncoding | SkippedForm:
    mnemonic, kinds = signature
    n = len(samples)
    words = [w for w, _ in samples]
    priors = priors or {}
    flag_at = flag_at or {}
    guard_at = guard_at or {}

    to_locate: list[tuple[int, str, list[int]]] = []
    enum_to_locate: list[tuple[int, str, list[str]]] = []
    slots: list[SlotEnc] = []

    # Guard: pred/negate are fields; uniform (@UP vs @P) is implied by the opcode, so
    # the form is uniform if any sample writes @UP.
    guard_const: dict[str, int] = {}
    guard_var: list[str] = []
    for name, vals in (("pred", [pi.guard.pred for _, pi in samples]),
                       ("negate", [pi.guard.negate for _, pi in samples])):
        if len(set(vals)) == 1:
            guard_const[name] = vals[0]
        else:
            guard_var.append(name)
            to_locate.append((GUARD_SLOT, name, vals))
    if any(pi.guard.uniform for _, pi in samples):
        guard_const["uniform"] = 1

    # Constant operands are kept verbatim; varying ones are decomposed.
    for i, kind in enumerate(kinds):
        raws = [pi.operands[i].raw for _, pi in samples]
        if len(set(raws)) == 1:
            slots.append(SlotEnc(index=i, kind=kind, fixed_raw=raws[0]))
            continue
        if kind not in SUPPORTED_KINDS:
            reason = samples[0][1].operands[i].reason or f"unsupported kind {kind}"
            return SkippedForm(mnemonic, kinds, n, f"slot {i}: varying {reason}")
        if kind == "imm":
            det = _detect_imm(raws, words)
            if det is None:
                return SkippedForm(mnemonic, kinds, n, f"slot {i}: immediate has no consistent codec")
            base, vals = det
            to_locate.append((i, "imm", vals))
            slots.append(SlotEnc(index=i, kind=kind, fixed_raw=None, imm_base=base))
            continue
        const_f: dict[str, int] = {}
        var_f: list[str] = []
        for name in samples[0][1].operands[i].values:
            vals = [pi.operands[i].values[name] for _, pi in samples]
            if len(set(vals)) == 1:
                const_f[name] = vals[0]
            else:
                var_f.append(name)
                to_locate.append((i, name, vals))
        # Symbols: constant ones go in meta, varying ones become enum fields. Samples
        # can carry different symbol keys, so an absent symbol counts as "".
        meta = dict(samples[0][1].operands[i].meta)
        sym_names: set[str] = set()
        for _, pi in samples:
            sym_names |= set(pi.operands[i].symbols)
        for name in sym_names:
            syms = [pi.operands[i].symbols.get(name, "") for _, pi in samples]
            if len(set(syms)) == 1:
                meta[f"sym:{name}"] = syms[0]
            else:
                enum_to_locate.append((i, name, syms))
        slots.append(SlotEnc(index=i, kind=kind, fixed_raw=None,
                             const_fields=const_f, var_fields=var_f, meta=meta))

    located: list[tuple[int, str, FieldLocation]] = []
    anchor_off_by_slot: dict[int, int] = {}
    # Registers/predicates first, so their flags can fall back on them.
    ordered = sorted(to_locate, key=lambda t: t[1] in _REG_FLAGS)
    for slot, name, vals in ordered:
        obs = list(zip(words, vals))
        loc = locate_field(name, obs, max_width=FIELD_MAX_WIDTH.get(name, 32))
        if loc is None:
            return SkippedForm(mnemonic, kinds, n, f"slot {slot} field {name!r}: no consistent placement")
        if not loc.offset_unique:
            # Ambiguous offset: try priors learned from other forms (same mnemonic and
            # slot, flag relative to its register, or the global guard offset). The
            # round-trip gate still checks the result.
            prior = priors.get((mnemonic, slot, name))
            if prior is None and name in _REG_FLAGS:
                prior = flag_at.get((name, anchor_off_by_slot.get(slot)))
            if prior is None and slot == GUARD_SLOT:
                prior = guard_at.get(name)
            loc = (locate_field(name, obs, max_width=FIELD_MAX_WIDTH.get(name, 32), require_offset=prior)
                   if prior is not None else None)
            if loc is None:
                return SkippedForm(mnemonic, kinds, n, f"slot {slot} field {name!r}: offset not unique")
        located.append((slot, name, loc))
        if name in _ANCHOR_NAMES:
            anchor_off_by_slot[slot] = loc.offset

    # Clamp each width to the gap before the next field.
    imm_base = {s.index: s.imm_base for s in slots if s.imm_base}
    offsets = sorted(loc.offset for _, _, loc in located)
    fields: list[FieldEnc] = []
    for slot, name, loc in located:
        nexts = [o for o in offsets if o > loc.offset]
        cap = (min(nexts) if nexts else WORD_BITS) - loc.offset
        if loc.min_width > cap:
            return SkippedForm(mnemonic, kinds, n, f"slot {slot} field {name!r}: overlaps neighbour")
        # Width: the codec's width for floats, the ISA width for fixed kinds, the
        # widest fit for signed fields, otherwise the narrowest fit (constant high
        # bits are left to the opcode template).
        if name == "imm" and imm_base.get(slot) in ("f32", "f16", "f64hi"):
            want = IMM_CODECS[imm_base[slot]][2]
        elif name in FIXED_WIDTH:
            want = FIXED_WIDTH[name]
        elif loc.signed:
            want = loc.max_width
        else:
            want = loc.min_width
        width = min(want, cap)
        confirmed = name in FIXED_WIDTH or width == loc.min_width == loc.max_width
        fields.append(FieldEnc(slot, name, loc.offset, width, confirmed,
                               loc.feasible_widths, loc.signed))

    for slot, name, syms in enum_to_locate:
        res = locate_enum_field(list(zip(words, syms)), max_width=FIELD_MAX_WIDTH.get(name, 8))
        if res is None:
            return SkippedForm(mnemonic, kinds, n, f"slot {slot} enum {name!r}: unresolved")
        off, width, code2sym = res
        fields.append(FieldEnc(slot, name, off, width, True, (width,), False, enum=code2sym))

    if not fields_disjoint([FieldLocation(f"{f.slot}:{f.name}", f.offset, True, (f.width,))
                            for f in fields]):
        return SkippedForm(mnemonic, kinds, n, "recovered fields overlap")

    field_mask = 0
    for f in fields:
        field_mask |= f.bit_mask()
    template_mask = template_value = 0
    control_bits: list[int] = []
    for b in range(WORD_BITS):
        if (field_mask >> b) & 1:
            continue
        ones = sum((w >> b) & 1 for w in words)
        if ones == 0:
            template_mask |= 1 << b
        elif ones == n:
            template_mask |= 1 << b
            template_value |= 1 << b
        else:
            control_bits.append(b)

    return FormEncoding(mnemonic, kinds, n, guard_const, guard_var, slots, fields,
                        template_mask, template_value, control_bits)


def recover_corpus(corpus: Corpus, *, min_samples: int = 2) -> RecoveryReport:
    groups, parse_errors = _group(corpus)
    forms: list[FormEncoding] = []
    skipped: list[SkippedForm] = []
    deferred: list[tuple] = []  # forms that only failed on an ambiguous offset
    for signature, samples in track(sorted(groups.items(), key=lambda kv: kv[0]),
                                    desc="recover forms", unit="form"):
        if len(samples) < min_samples:
            skipped.append(SkippedForm(signature[0], signature[1], len(samples), "too few samples"))
            continue
        result = _recover_form(signature, samples)
        if isinstance(result, FormEncoding):
            forms.append(result)
        elif "offset not unique" in result.reason:
            deferred.append((signature, samples))
        else:
            skipped.append(result)

    # Retry the deferred forms with offsets learned from the clean ones.
    priors = _offset_priors(forms)
    flag_at = _flag_offset_priors(forms)
    guard_at = _guard_offset_priors(forms)
    for signature, samples in track(deferred, desc="retry deferred", unit="form"):
        result = _recover_form(signature, samples, priors, flag_at, guard_at)
        (forms if isinstance(result, FormEncoding) else skipped).append(result)

    _propagate_flag_fields(forms)
    # Unfold constant operands, then roll back any unfolding that adds collisions.
    shadows_before = _shadow_counts(_check_uniqueness(forms, groups))
    _unfold_constant_operands(forms, groups, _offset_priors(forms),
                              _structural_offset_priors(forms))
    _revert_harmful_unfolds(forms, groups, shadows_before)
    _drop_global_control_from_templates(forms)
    _mark_optional_predicates(forms)
    collisions = _check_uniqueness(forms, groups)
    return RecoveryReport(corpus.provenance.sm_version, corpus.provenance.toolkit_version,
                          forms, skipped, parse_errors, collisions)


def _mark_optional_predicates(forms: list[FormEncoding]) -> None:
    """Mark predicate slots that nvdisasm omits when they are ``PT``."""
    sigs = {(f.mnemonic, f.operand_kinds) for f in forms}
    for form in forms:
        for slot in form.slots:
            if slot.kind not in ("pred", "upred"):
                continue
            without = form.operand_kinds[:slot.index] + form.operand_kinds[slot.index + 1:]
            if (form.mnemonic, without) in sigs:
                slot.omit_if_pt = True


def _check_uniqueness(forms: list[FormEncoding], groups: dict, *,
                      sample: int = 40) -> list[TemplateCollision]:
    """Forms whose opcode template also matches another form's words."""
    matchers = [(f.template_mask, f.template_value, (f.mnemonic, f.operand_kinds)) for f in forms]
    collisions: list[TemplateCollision] = []
    for f in forms:
        sig = (f.mnemonic, f.operand_kinds)
        words = [w for w, _ in groups.get(sig, [])[:sample]]
        if not words:
            continue
        per_shadower: Counter = Counter()
        for mask, val, other_sig in matchers:
            if other_sig == sig:
                continue
            hits = sum(1 for w in words if (w & mask) == val)
            if hits:
                per_shadower[other_sig] += hits
        for other_sig, hits in per_shadower.items():
            collisions.append(TemplateCollision(sig, other_sig, hits))
    collisions.sort(key=lambda c: c.count, reverse=True)
    return collisions


def _offset_priors(forms: list[FormEncoding]) -> dict[tuple, int]:
    """(mnemonic, slot, field) -> offset, where all forms agree."""
    seen: dict[tuple, set[int]] = defaultdict(set)
    for form in forms:
        for f in form.fields:
            if f.slot >= 0:
                seen[(form.mnemonic, f.slot, f.name)].add(f.offset)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def _slot_ordinals(kinds: tuple[str, ...]) -> dict[int, int]:
    """Slot index -> its position among operands of the same kind."""
    ordinal: dict[int, int] = {}
    seen: Counter = Counter()
    for i, k in enumerate(kinds):
        ordinal[i] = seen[k]
        seen[k] += 1
    return ordinal


def _structural_offset_priors(forms: list[FormEncoding]) -> dict[tuple, list[int]]:
    """(kind, kind-ordinal, field) -> candidate offsets, most common first."""
    seen: dict[tuple, Counter] = defaultdict(Counter)
    for form in forms:
        ordinal = _slot_ordinals(form.operand_kinds)
        by_index = {s.index: s.kind for s in form.slots}
        for f in form.fields:
            if f.slot >= 0 and f.slot in by_index:
                seen[(by_index[f.slot], ordinal[f.slot], f.name)][f.offset] += 1
    return {k: [off for off, _ in c.most_common()] for k, c in seen.items()}


def _flag_offset_priors(forms: list[FormEncoding]) -> dict[tuple[str, int], int]:
    """(flag, anchor offset) -> flag offset, where all forms agree."""
    obs: dict[tuple[str, int], set[int]] = defaultdict(set)
    for form in forms:
        for f in form.fields:
            if f.name not in _REG_FLAGS:
                continue
            anchor_off = next((g.offset for g in form.fields
                               if g.slot == f.slot and g.name in _FLAG_ANCHORS[f.name]), None)
            if anchor_off is not None:
                obs[(f.name, anchor_off)].add(f.offset)
    return {k: next(iter(v)) for k, v in obs.items() if len(v) == 1}


def _guard_offset_priors(forms: list[FormEncoding]) -> dict[str, int]:
    """Guard field -> offset, where all forms agree."""
    obs: dict[str, set[int]] = defaultdict(set)
    for form in forms:
        for f in form.fields:
            if f.slot == GUARD_SLOT:
                obs[f.name].add(f.offset)
    return {k: next(iter(v)) for k, v in obs.items() if len(v) == 1}


def _propagate_flag_fields(forms: list[FormEncoding]) -> None:
    """Add flag fields to forms where the flag never varied."""
    for flag in ("reuse", "neg", "bnot"):
        obs: dict[int, set[int]] = defaultdict(set)
        for form in forms:
            for f in form.fields:
                if f.name != flag:
                    continue
                reg_off = next((g.offset for g in form.fields
                                if g.slot == f.slot and g.name in ("reg", "ureg")), None)
                if reg_off is not None:
                    obs[reg_off].add(f.offset)
        at = {reg_off: next(iter(v)) for reg_off, v in obs.items() if len(v) == 1}
        if not at:
            continue
        # If any form with that register has the bit fixed to 1, it is an opcode bit
        # (e.g. VIMNMX's signed/unsigned selector), not this flag.
        discriminator = set()
        for reg_off, fb in at.items():
            for form in forms:
                if ((form.template_mask >> fb) & 1 and (form.template_value >> fb) & 1
                        and any(g.offset == reg_off and g.name in ("reg", "ureg")
                                for g in form.fields)):
                    discriminator.add(fb)
                    break
        for form in forms:
            have = {(f.slot, f.name) for f in form.fields}
            for f in list(form.fields):
                if f.name not in ("reg", "ureg") or (f.slot, flag) in have:
                    continue
                fb = at.get(f.offset)
                if fb is None or not (form.template_mask >> fb) & 1 or fb in discriminator:
                    continue
                form.template_mask &= ~(1 << fb)
                form.template_value &= ~(1 << fb)
                form.fields.append(FieldEnc(f.slot, flag, fb, 1, True, (1,), False))
                for s in form.slots:
                    if s.index == f.slot:
                        s.const_fields.pop(flag, None)


def _control_region(forms: list[FormEncoding]) -> int:
    """Mask of the control/scheduling bits in the word."""
    nf = len(forms)
    if not nf:
        return 0
    varies: Counter = Counter()
    for form in forms:
        for b in form.control_bits:
            varies[b] += 1
    if not varies:
        return 0
    peak = max(varies.values())
    anchors = [b for b, c in varies.items() if c >= 0.9 * peak]
    region = 0
    for a in anchors:
        lo = hi = a
        while (lo - 1) in varies:
            lo -= 1
        while (hi + 1) in varies:
            hi += 1
        for b in range(lo, hi + 1):
            region |= 1 << b
    return region


def _snapshot(form: FormEncoding) -> None:
    """Save the form's encoding before unfolding, so it can be restored."""
    if getattr(form, "_pre_unfold", None) is not None:
        return
    form._pre_unfold = (
        form.template_mask, form.template_value, list(form.fields),
        [(s.fixed_raw, dict(s.const_fields), list(s.var_fields), dict(s.meta))
         for s in form.slots],
    )


def _restore(form: FormEncoding) -> bool:
    """Undo this form's unfolding; True if anything changed."""
    snap = getattr(form, "_pre_unfold", None)
    if snap is None:
        return False
    mask, value, fields, slots = snap
    if (mask, value) == (form.template_mask, form.template_value):
        return False
    form.template_mask, form.template_value = mask, value
    form.fields = list(fields)
    for slot, (raw, const, var, meta) in zip(form.slots, slots):
        slot.fixed_raw, slot.const_fields = raw, dict(const)
        slot.var_fields, slot.meta = list(var), dict(meta)
    return True


def _shadow_counts(collisions: list) -> Counter:
    """Per form: how many other forms' words its template claims."""
    tally: Counter = Counter()
    for c in collisions:
        tally[c.shadower] += c.count
    return tally


def _revert_harmful_unfolds(forms: list[FormEncoding], groups: dict,
                            before: Counter) -> None:
    """Restore any form that now claims more of other forms' words than before."""
    after = _shadow_counts(_check_uniqueness(forms, groups))
    for form in forms:
        sig = (form.mnemonic, form.operand_kinds)
        if after.get(sig, 0) > before.get(sig, 0):
            _restore(form)


def _unfold_constant_operands(forms: list[FormEncoding], groups: dict,
                              priors: dict, struct: dict) -> None:
    """Turn constant register/predicate operands back into fields."""
    for form in forms:
        samples = groups.get((form.mnemonic, form.operand_kinds))
        if not samples:
            continue
        _snapshot(form)
        words = [w for w, _ in samples]
        ordinal = _slot_ordinals(form.operand_kinds)
        as_loc = lambda f: FieldLocation(f"{f.slot}:{f.name}", f.offset, True, (f.width,))
        taken = [as_loc(f) for f in form.fields]
        for slot in form.slots:
            if slot.fixed_raw is None:
                continue
            op = samples[0][1].operands[slot.index]
            # Only the register/predicate index is placed; single-bit flags would
            # validate against an all-zero column by luck.
            placeable = {n: v for n, v in op.values.items()
                         if n in _ANCHOR_NAMES and n in FIXED_WIDTH}
            if not placeable or not op.supported:
                continue
            new_fields: list[FieldEnc] = []
            for name, value in sorted(placeable.items()):
                width = FIXED_WIDTH[name]
                mask = (1 << width) - 1
                cands = []
                p = priors.get((form.mnemonic, slot.index, name))
                if p is not None:
                    cands.append(p)
                cands += struct.get((slot.kind, ordinal[slot.index], name), [])
                for off in cands:
                    if off + width > WORD_BITS:
                        continue
                    if any(((w >> off) & mask) != value for w in words):
                        continue
                    cand = FieldLocation(f"{slot.index}:{name}", off, True, (width,))
                    if not fields_disjoint(taken + [as_loc(f) for f in new_fields]
                                           + [cand]):
                        continue
                    new_fields.append(FieldEnc(slot.index, name, off, width, True,
                                               (width,), False))
                    break
            if len(new_fields) != len(placeable):
                continue    # all or nothing
            slot.fixed_raw = None
            slot.const_fields = {n: v for n, v in op.values.items() if n not in placeable}
            slot.var_fields = sorted(placeable)
            slot.meta = dict(op.meta) | {f"sym:{k}": v for k, v in op.symbols.items()}
            for fe in new_fields:
                form.fields.append(fe)
                taken.append(FieldLocation(f"{fe.slot}:{fe.name}", fe.offset, True,
                                           (fe.width,)))
                form.template_mask &= ~fe.bit_mask()
                form.template_value &= ~fe.bit_mask()


def _drop_global_control_from_templates(forms: list[FormEncoding]) -> None:
    """Drop bits that vary in any form from every opcode template."""
    global_control = 0
    for form in forms:
        for b in form.control_bits:
            global_control |= 1 << b

    # Keep a bit if it is the only thing separating two templates, unless it lies in
    # the control word, which is never opcode.
    control_word = _control_region(forms)
    keep = 0
    for i, a in enumerate(forms):
        for b in forms[i + 1:]:
            shared = a.template_mask & b.template_mask
            diff = (a.template_value ^ b.template_value) & shared
            if diff and (diff & ~global_control) == 0:
                keep |= diff
    droppable = (global_control & ~keep) | control_word

    for form in forms:
        overfit = form.template_mask & droppable
        if not overfit:
            continue
        form.template_mask &= ~overfit
        form.template_value &= ~overfit
        form.control_bits = sorted(set(form.control_bits) | _bits(overfit))


def _bits(mask: int) -> set[int]:
    return {i for i in range(WORD_BITS) if (mask >> i) & 1}


def form_to_table(form: FormEncoding, sm_version: str, toolkit_version: str) -> dict:
    return {
        "form_id": form.form_id,
        "mnemonic": form.mnemonic,
        "operand_kinds": list(form.operand_kinds),
        "sm_version": sm_version,
        "toolkit_version": toolkit_version,
        "word_bits": WORD_BITS,
        "n_samples": form.n_samples,
        "guard": {"const_fields": dict(sorted(form.guard_const.items())),
                  "var_fields": sorted(form.guard_var)},
        "slots": [
            {"index": s.index, "kind": s.kind, "fixed_raw": s.fixed_raw,
             "const_fields": dict(sorted(s.const_fields.items())),
             "var_fields": sorted(s.var_fields),
             "imm_base": s.imm_base, "meta": s.meta,
             **({"omit_if_pt": True} if s.omit_if_pt else {})}
            for s in form.slots
        ],
        "fields": [
            {"slot": f.slot, "name": f.name, "offset": f.offset, "width": f.width,
             "signed": f.signed,
             "width_status": "confirmed" if f.width_confirmed else "hypothesis",
             "feasible_widths": list(f.feasible_widths),
             **({"enum": {str(c): s for c, s in f.enum.items()}} if f.enum else {})}
            for f in sorted(form.fields, key=lambda f: (f.slot, f.offset))
        ],
        "opcode": {"template_mask": f"{form.template_mask:#034x}",
                   "template_value": f"{form.template_value:#034x}"},
        "control_unmodeled_bits": form.control_bits,
    }
