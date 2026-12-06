"""Command-line entry point for the SASS encoding-recovery engine."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from scripts.codec import Codec, FormTable, roundtrip
from scripts.oracle import corpus_path, detect, extract_corpus, sample_records
from scripts.util import track
from scripts.records import Corpus
from scripts.recover import form_to_table, recover_corpus
from scripts.text import parse

ROOT = Path(__file__).resolve().parent.parent

# Relative targets print as `0x1140`; any other backtick is a symbol name.
_REL_TARGET = re.compile(r"`[+-]?0x[0-9a-f]+`")

# Indirect-branch target lists come from cubin metadata, not the word.
_TARGET_ANNOTATION = re.compile(r'\(\*"BRANCH_TARGETS[^"]*"\*\)')


def _symbolic_target(asm: str) -> bool:
    """True if ``asm`` names something not encoded in the word (a fundamental miss)."""
    return "`" in _REL_TARGET.sub("", asm) or bool(_TARGET_ANNOTATION.search(asm))


def _skip_category(reason: str) -> str:
    """Map a skip reason (which embeds slot/field names) to its general cause."""
    checks = (
        ("offset not unique", "field offset not unique (need more/minimal-pair samples)"),
        ("too few samples", "too few samples"),
        ("no consistent placement", "field has no consistent placement"),
        ("overlaps neighbour", "recovered fields overlap"),
        ("fields overlap", "recovered fields overlap"),
        ("immediate has no consistent codec", "immediate has no consistent codec"),
        ("unresolved", "enum symbol map unresolved"),
        ("symbolic target", "symbolic branch/call target (FUNDAMENTAL: not encoded)"),
        ("branch target/label", "varying branch target/label"),
        ("unrecognized operand", "unrecognized operand kind (no grammar rule)"),
        ("memory descriptor", "unmodeled memory operand"),
        ("unsupported kind", "unsupported operand kind"),
    )
    for needle, label in checks:
        if needle in reason:
            return label
    return reason


def _signature(asm: str):
    pi = parse(asm)
    return (pi.mnemonic, tuple(op.kind for op in pi.operands))


def cmd_extract(args) -> int:
    tk = detect()
    if tk is None:
        print("CUDA toolkit (cuobjdump/nvdisasm) not found.", flush=True)
        return 1
    source = Path(args.source) if args.source else ROOT / "corpus" / "bin_recover"
    if not source.is_dir():
        raise SystemExit(
            f"not a directory: {source} (default is corpus/bin_recover/). extract scans "
            "one directory of binaries and writes one corpus; put the binaries you want "
            "in a directory, point extract at it, and --name the result.")
    if not any(p.is_file() for p in source.iterdir()):
        raise SystemExit(f"no binaries in {source} — nothing to extract.")
    corpus = extract_corpus(
        source, args.sm, tk=tk, n_cubins=args.n_cubins,
        per_form_cap=args.per_form_cap, dedup=not args.no_dedup,
        signature_of=_signature,
    )
    out = corpus_path(args.sm, tk.toolkit_version, name=args.name)
    corpus.save(out)
    print(f"\nwrote {len(corpus.instructions)} records -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    return 0


def _resolve_corpus(sm: str, explicit: str | None) -> tuple[Corpus, Path]:
    """Load ``--corpus``, or the only corpus in ``corpus/<sm>/``; never guess."""
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"no such corpus: {path}")
        return Corpus.load(path), path

    corpus_dir = ROOT / "corpus" / sm
    candidates = sorted(p for p in corpus_dir.glob("*.json")
                        if not p.name.endswith(".test.json"))
    if not candidates:
        raise SystemExit(
            f"no corpus for {sm} in corpus/{sm}/ (run `extract --sm {sm}` first)")
    if len(candidates) > 1:
        listing = "\n".join(f"  --corpus corpus/{sm}/{p.name}" for p in candidates)
        raise SystemExit(
            f"{len(candidates)} corpora for {sm}; name the one you want with "
            f"--corpus:\n{listing}")
    return Corpus.load(candidates[0]), candidates[0]


def build_coverage_report(sm: str, corpus: Corpus, report, rt, ok_ids: set,
                          ) -> tuple[dict, list]:
    """Build the ``_coverage.json`` sidecar written next to the tables."""
    failed = [f for f in report.forms if f.form_id not in ok_ids]
    emitted_sigs = {(f.mnemonic, f.operand_kinds) for f in report.forms
                    if f.form_id in ok_ids}
    collisions = [c for c in report.collisions
                  if c.shadowed in emitted_sigs and c.shadower in emitted_sigs]
    coverage = {
        "sm_version": sm,
        "toolkit_version": report.toolkit_version,
        "n_corpus": len(corpus.instructions),
        "corpus_source": corpus.provenance.source,
        "forms_emitted": len(ok_ids),
        "forms_failed_roundtrip": [
            {"form_id": f.form_id, "checked": rt.per_form[f.form_id].checked,
             "disasm_ok": rt.per_form[f.form_id].disasm_ok,
             "encode_ok": rt.per_form[f.form_id].encode_ok,
             "examples": rt.per_form[f.form_id].examples_bad[:2]}
            for f in failed
        ],
        "forms_skipped": [
            {"mnemonic": s.mnemonic, "operand_kinds": list(s.operand_kinds),
             "n_samples": s.n_samples, "reason": s.reason}
            for s in report.skipped
        ],
        "parse_errors": report.parse_errors,
        "unclaimed_instructions": rt.unclaimed,
        "template_collisions": [
            {"shadowed": [c.shadowed[0], list(c.shadowed[1])],
             "shadower": [c.shadower[0], list(c.shadower[1])], "count": c.count}
            for c in collisions
        ],
    }
    return coverage, collisions


def cmd_recover(args) -> int:
    corpus, path = _resolve_corpus(args.sm, args.corpus)
    print(f"{args.sm}: {len(corpus.instructions)} corpus instructions from "
          f"{path.name} (toolkit {corpus.provenance.toolkit_version})")

    report = recover_corpus(corpus, min_samples=args.min_samples)
    codec = Codec([FormTable.from_json(form_to_table(f, args.sm, report.toolkit_version))
                   for f in report.forms])
    rt = roundtrip(codec, corpus)
    ok_ids = {fid for fid, r in rt.per_form.items() if r.ok}
    failed = [f for f in report.forms if f.form_id not in ok_ids]

    out_dir = ROOT / "tables" / args.sm
    if out_dir.exists():
        for old in out_dir.glob("*.json"):
            old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in report.forms:
        if f.form_id in ok_ids:  # only forms that round-trip are emitted
            (out_dir / f"{f.form_id}.json").write_text(
                json.dumps(form_to_table(f, args.sm, report.toolkit_version), indent=2) + "\n")

    print(f"\nrecovered {len(report.forms)} forms; emitting {len(ok_ids)} that round-trip cleanly")
    for f in sorted(failed, key=lambda f: f.form_id):
        r = rt.per_form[f.form_id]
        print(f"  !! {f.form_id:44} disasm={r.disasm_ok}/{r.checked} encode={r.encode_ok}/{r.checked}")
        for exp, got in r.examples_bad[:1]:
            print(f"        expected {exp!r}\n        got      {got!r}")

    reasons = Counter(_skip_category(s.reason) for s in report.skipped)
    print(f"\nskipped {len(report.skipped)} forms (by cause):")
    for reason, count in reasons.most_common():
        print(f"  {count:4} x {reason}")

    coverage, collisions = build_coverage_report(args.sm, corpus, report, rt, ok_ids)
    if collisions:
        n_forms = len({c.shadowed for c in collisions})
        print(f"\n{n_forms} forms have template collisions (ambiguous dispatch); top:")
        for c in collisions[:8]:
            print(f"  {c.shadowed[0]} {list(c.shadowed[1])}  <- also matches  {c.shadower[0]}  ({c.count})")

    (out_dir / "_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(f"\nwrote {len(ok_ids)} tables + _coverage.json -> {out_dir}")
    if report.parse_errors:
        print(f"WARNING: {len(report.parse_errors)} parse errors (see _coverage.json)")
    return 0


def cmd_evaluate(args) -> int:
    codec = Codec.load_dir(ROOT / "tables" / args.sm)
    if not codec.forms:
        raise SystemExit(f"no tables for {args.sm} (run `recover` first)")

    if args.binary:
        records = sample_records(Path(args.binary), args.sm, skip=args.skip, n=args.n_cubins)
        n = args.n_cubins or "all"
        source = f"{n} held-out cubins from {Path(args.binary).name} (skipping first {args.skip})"
    else:
        corpus, path = _resolve_corpus(args.sm, args.corpus)
        records = corpus.instructions
        source = f"corpus {path.name} ({corpus.provenance.source})"

    correct = claimed_wrong = unclaimed = labels = 0
    misses: Counter = Counter()
    wrong_examples: list[tuple[str, str]] = []
    for rec in track(records, desc="evaluate", unit="insn"):
        if _symbolic_target(rec.asm):
            labels += 1
        out = codec.disassemble(rec.word)
        if out == rec.asm:
            correct += 1
        elif out is not None:
            claimed_wrong += 1
            if len(wrong_examples) < 5:
                wrong_examples.append((rec.asm, out))
        else:
            unclaimed += 1
            misses[parse(rec.asm).mnemonic] += 1

    total = len(records) or 1
    matchable = (len(records) - labels) or 1
    print(f"evaluated {len(records)} instructions from {source}\n")
    print(f"  correct        {correct:>8}  ({100 * correct / total:5.1f}%)   disassembly matches nvdisasm exactly")
    print(f"  claimed-wrong  {claimed_wrong:>8}  ({100 * claimed_wrong / total:5.1f}%)   a form matched but text differed")
    print(f"  unclaimed      {unclaimed:>8}  ({100 * unclaimed / total:5.1f}%)   no recovered form matched")
    print(f"  (of which {labels} are symbolic-name targets (function/label), structurally unmatchable)")
    print(f"\n  coverage of matchable (non-label) instructions: {100 * correct / matchable:.1f}%")
    if wrong_examples:
        print("\n  claimed-wrong examples:")
        for exp, got in wrong_examples:
            print(f"    expected {exp!r}\n    got      {got!r}")
    if misses:
        print("\n  top unclaimed mnemonics (what to model next):")
        for mnem, ct in misses.most_common(12):
            print(f"    {ct:>7}  {mnem}")
    return 0


def classify_miss(sig, claimed: bool, emitted: set, skip_reason: dict) -> tuple[str, str]:
    """Classify one missed instruction as ``(cause, bucket)``."""
    if claimed:
        if sig in emitted:
            return "pipeline: dispatch collision (right form exists)", "pipeline"
        return "corpus: missing sibling form (a wrong one claimed it)", "corpus"
    if sig in emitted:
        return "corpus: template overfit (form exists, held-out bit differs)", "corpus"
    if sig in skip_reason:
        r = skip_reason[sig]
        if "offset not unique" in r or "too few" in r:
            return "corpus: under-sampled (offset not unique / too few)", "corpus"
        if "enum" in r:
            return "corpus: enum under-constrained (too few symbols)", "corpus"
        return "pipeline: unsupported encoding/operand", "pipeline"
    return "corpus: form absent from training", "corpus"


def cmd_attribute(args) -> int:
    """Split held-out misses into corpus-, pipeline- and fundamentally-limited."""
    codec = Codec.load_dir(ROOT / "tables" / args.sm)
    emitted = {(f.mnemonic, f.operand_kinds) for f in codec.forms}
    cov = json.loads((ROOT / "tables" / args.sm / "_coverage.json").read_text())
    skip_reason = {(s["mnemonic"], tuple(s["operand_kinds"])): s["reason"]
                   for s in cov["forms_skipped"]}
    if args.binary:
        records = sample_records(Path(args.binary), args.sm, skip=args.skip, n=args.n_cubins)
    elif args.corpus:
        records = _resolve_corpus(args.sm, args.corpus)[0].instructions
    else:
        raise SystemExit("attribute needs a held-out set: pass --binary, or --corpus "
                         "naming a corpus the tables were NOT recovered from")

    tally: Counter = Counter()
    bucket: Counter = Counter()
    correct = 0
    for rec in track(records, desc="attribute", unit="insn"):
        pi = parse(rec.asm)
        sig = (pi.mnemonic, tuple(op.kind for op in pi.operands))
        if _symbolic_target(rec.asm):
            tally["fundamental: symbolic-name target (function/label)"] += 1
            bucket["fundamental"] += 1
            continue
        got = codec.disassemble(rec.word)
        if got == rec.asm:
            correct += 1
            continue
        cause, b = classify_miss(sig, got is not None, emitted, skip_reason)
        tally[cause] += 1
        bucket[b] += 1

    total = len(records) or 1
    matchable = total - bucket["fundamental"]
    misses = total - correct
    print(f"attributed {total} held-out instructions ({args.sm})\n")
    print(f"  correct: {correct} ({100*correct/total:.1f}%)   misses: {misses}\n")
    print("  cause breakdown (share of all misses):")
    for cause, ct in tally.most_common():
        print(f"    {100*ct/misses:5.1f}%  {ct:>7}  {cause}")
    print("\n  attribution of misses:")
    for b in ("corpus", "pipeline", "fundamental"):
        print(f"    {b:12} {bucket[b]:>7}  ({100*bucket[b]/misses:.1f}% of misses)")
    print(f"\n  of matchable (non-label) instructions: {100*correct/matchable:.1f}% correct; "
          f"corpus-limited gap {100*bucket['corpus']/matchable:.1f}%, pipeline-limited gap "
          f"{100*bucket['pipeline']/matchable:.1f}%")
    return 0


def _recovered_arches() -> list[str]:
    """Every arch with recovered tables, oldest SM first."""
    from scripts.sleigh import sm_number
    return sorted((p.name for p in (ROOT / "tables").glob("sm_*")
                   if p.is_dir() and any(q.name != "_coverage.json" for q in p.glob("*.json"))),
                  key=sm_number)


def cmd_sleigh(args) -> int:
    from scripts.sleigh import LDEFS_NAME, generate, generate_ldefs, sm_number

    sms = _recovered_arches() if "all" in args.sm else list(dict.fromkeys(args.sm))
    if not sms:
        raise SystemExit("no recovered tables in tables/ (run `recover` first)")
    for sm in sms:                      # reject typos up front
        try:
            sm_number(sm)
        except ValueError as e:
            raise SystemExit(str(e))
    if args.tables and len(sms) != 1:
        raise SystemExit("--tables names one arch's tables, so it needs exactly one --sm")

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "NVGhidra" / "data" / "languages"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sm in sms:
        tables_dir = Path(args.tables) if args.tables else ROOT / "tables" / sm
        if not tables_dir.is_dir() or not any(
                p.name != "_coverage.json" for p in tables_dir.glob("*.json")):
            raise SystemExit(f"no tables for {sm} in {tables_dir} (run `recover --sm {sm}` first)")
        text, n_forms, n_constructors, n_skipped = generate(tables_dir, sm)
        out = out_dir / f"{sm}.slaspec"
        out.write_text(text)
        print(f"wrote {out} ({len(text.splitlines())} lines, "
              f"{n_constructors} constructors, {n_skipped}/{n_forms} forms skipped)")

    # Ghidra rejects the .ldefs if any listed variant is missing, so list exactly the
    # specs present in the directory.
    present = sorted((p.stem for p in out_dir.glob("sm_*.slaspec")), key=sm_number)
    ldefs = out_dir / LDEFS_NAME
    ldefs.write_text(generate_ldefs(present))
    print(f"wrote {ldefs} ({len(present)} variants: {', '.join(present)})")
    return 0


def _regenerable_artifacts(include_corpus: bool = False) -> list[Path]:
    """Paths that recover, sleigh and the extension build regenerate."""
    langs = ROOT / "NVGhidra" / "data" / "languages"
    paths: list[Path] = []
    paths += sorted((ROOT / "tables").glob("*"))
    paths += (sorted(langs.glob("*.slaspec")) + sorted(langs.glob("*.sla"))
              + sorted(langs.glob("*.ldefs")))
    paths += sorted((ROOT / "NVGhidra" / "dist").glob("*.zip"))
    paths += [p for p in ROOT.rglob("__pycache__")
              if ".venv" not in p.parts and "venv" not in p.parts]
    if include_corpus:
        # only the extracted corpus/sm_XX/ JSON, never the input binaries or sources
        paths += sorted(p for p in (ROOT / "corpus").glob("sm_*") if p.is_dir())
    return [p for p in paths if p.exists()]


def cmd_reset(args) -> int:
    targets = _regenerable_artifacts(include_corpus=args.include_corpus)
    if not targets:
        print("nothing to reset — no regenerable artifacts present.")
        return 0
    verb = "would remove" if args.dry_run else "removing"
    for p in targets:
        rel = p.relative_to(ROOT)
        print(f"  {verb} {rel}{'/' if p.is_dir() else ''}")
        if not args.dry_run:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    n = len(targets)
    if args.include_corpus:
        print("  (corpus removed — rebuilding it needs the CUDA toolkit: `extract`)")
    if args.dry_run:
        print(f"\n{n} artifact(s) would be removed (dry run; re-run without --dry-run).")
    else:
        print(f"\nremoved {n} artifact(s). Regenerate with: "
              f"{'extract -> ' if args.include_corpus else ''}recover -> "
              f"sleigh -> the sleigh compiler -> build the extension.")
    return 0


def cmd_ablate(args) -> int:
    """Hand off to scripts.ablate, which has its own subcommands."""
    from scripts.ablate import main as ablate_main
    return ablate_main(args.rest)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="scripts", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="extract every sm_XX cubin from one directory "
                       "of binaries into a single named corpus")
    e.add_argument("source", nargs="?", default=None,
                   help="directory of binaries to scan (default: corpus/bin_recover/)")
    e.add_argument("--name", default=None,
                   help="name this corpus: corpus/<sm>/<sm>__toolkit-<ver>__<name>.json "
                        "(default: unnamed). Use it to keep corpora from different "
                        "source directories side by side — e.g. a recovery corpus and "
                        "an independently sourced held-out one")
    e.add_argument("--sm", default="sm_120", help="target arch (default sm_120)")
    e.add_argument("--n-cubins", type=int, default=0, dest="n_cubins",
                   help="extract only the first N merged cubins in file order (default 0 = all)")
    e.add_argument("--per-form-cap", type=int, default=0, dest="per_form_cap",
                   help="cap samples kept per form signature (default 0 = unlimited)")
    e.add_argument("--no-dedup", dest="no_dedup", action="store_true",
                   help="keep every instruction, including repeated (assembly, word) "
                        "pairs, so the corpus preserves the instruction mix of the real "
                        "binaries. Use it for a corpus to be measured against; the "
                        "default dedup suits a corpus to recover from")
    e.set_defaults(func=cmd_extract)

    r = sub.add_parser("recover", help="recover encoding tables from the cached corpus")
    r.add_argument("--sm", default="sm_120", help="target arch (default sm_120)")
    r.add_argument("--corpus", help="corpus json to recover from (default: the sole "
                   "*.json in corpus/<sm>/; required once there is more than one)")
    r.add_argument("--min-samples", type=int, default=2, dest="min_samples",
                   help="skip any form with fewer than this many samples (default 2)")
    r.set_defaults(func=cmd_recover)

    v = sub.add_parser("evaluate", help="report disassembly coverage vs nvdisasm")
    v.add_argument("--sm", default="sm_120", help="target arch (default sm_120)")
    v.add_argument("--corpus", help="corpus json to evaluate on (default: the sole "
                   "*.json in corpus/<sm>/, which is in-sample; name a separately "
                   "extracted corpus to measure held-out)")
    v.add_argument("--binary", help="instead evaluate on held-out cubins from this binary (needs toolkit)")
    v.add_argument("--skip", type=int, default=0,
                   help="held-out binary: skip the first N cubins (default 0)")
    v.add_argument("--n-cubins", type=int, default=0, dest="n_cubins",
                   help="held-out binary: evaluate this many cubins (default 0 = all)")
    v.set_defaults(func=cmd_evaluate)

    a = sub.add_parser("attribute", help="attribute held-out misses to corpus vs pipeline limits")
    a.add_argument("--sm", default="sm_120", help="target arch (default sm_120)")
    a.add_argument("--binary", help="held-out cubins from this binary (needs toolkit)")
    a.add_argument("--corpus", help="instead attribute over this corpus json — it must "
                   "be one the tables were NOT recovered from, or the result is in-sample")
    a.add_argument("--skip", type=int, default=0,
                   help="held-out binary: skip the first N cubins (default 0)")
    a.add_argument("--n-cubins", type=int, default=0, dest="n_cubins",
                   help="attribute this many held-out cubins (default 0 = all)")
    a.set_defaults(func=cmd_attribute)

    sl = sub.add_parser("sleigh", help="generate the Ghidra SLEIGH .slaspec(s) from recovered tables")
    sl.add_argument("--sm", nargs="+", default=["sm_120"], metavar="SM",
                    help="target arch(es), one Ghidra language variant each; "
                         "'all' = every arch with tables (default sm_120)")
    sl.add_argument("--tables", help="tables dir for a single --sm (default tables/<sm>)")
    sl.add_argument("-o", "--out-dir", dest="out_dir",
                    help="language dir to write <sm>.slaspec + the shared .ldefs into "
                         "(default NVGhidra/data/languages)")
    sl.set_defaults(func=cmd_sleigh)

    rs = sub.add_parser("reset", help="remove all regenerable artifacts (tables, "
                        "generated slaspec/sla, dist zips, __pycache__)")
    rs.add_argument("--dry-run", action="store_true",
                    help="list what would be removed without deleting anything")
    rs.add_argument("--include-corpus", action="store_true",
                    help="also delete corpus/<sm>/ (needs the CUDA toolkit to rebuild)")
    rs.set_defaults(func=cmd_reset)

    ab = sub.add_parser("ablate", help="corpus-composition ablation: which recovery "
                        "sources buy coverage (prepare | run | table)")
    ab.add_argument("rest", nargs=argparse.REMAINDER, metavar="...",
                    help="passed through: `ablate run --help` for its options")
    ab.set_defaults(func=cmd_ablate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
