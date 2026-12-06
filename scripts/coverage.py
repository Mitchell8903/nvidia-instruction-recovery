"""Coverage benchmarks: held-out sweep and cross-architecture matrix."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from scripts.cli import (ROOT, _signature, _symbolic_target, build_coverage_report,
                         classify_miss)
from scripts.text import parse
from scripts.codec import Codec, FormTable, roundtrip
from scripts.oracle import corpus_path, detect, extract_corpus
from scripts.records import Corpus
from scripts.recover import form_to_table, recover_corpus

# corpus/bin_recover/ -> __recover; each corpus/bin_holdout_<domain>/ -> __holdout_<domain>.
RESULTS = ROOT / "results"
BIN_RECOVER = ROOT / "corpus" / "bin_recover"
RECOVER_NAME = "recover"
HOLDOUT_DIR_PREFIX = "bin_holdout_"
HOLDOUT_NAME_PREFIX = "holdout_"


def holdout_dirs(domains: list[str] | None = None) -> dict[str, Path]:
    """``domain -> directory`` for every non-empty ``corpus/bin_holdout_<domain>/``."""
    found = {d.name[len(HOLDOUT_DIR_PREFIX):]: d
             for d in sorted((ROOT / "corpus").glob(f"{HOLDOUT_DIR_PREFIX}*"))
             if d.is_dir()}
    if not found:
        raise SystemExit(
            f"no held-out directories: expected corpus/{HOLDOUT_DIR_PREFIX}<domain>/, "
            "one per workload (e.g. bin_holdout_hashcat/, bin_holdout_llama/)")
    if domains:
        missing = [d for d in domains if d not in found]
        if missing:
            raise SystemExit(f"no such holdout domain(s): {', '.join(missing)} "
                             f"(have: {', '.join(found)})")
        found = {d: found[d] for d in domains}
    empty = [d for d, p in found.items() if not any(f.is_file() for f in p.iterdir())]
    if empty:
        raise SystemExit(
            f"held-out director{'y' if len(empty) == 1 else 'ies'} with no binaries: "
            f"{', '.join(HOLDOUT_DIR_PREFIX + d for d in empty)}. Fill or remove "
            "them — an empty domain would silently report as 0 instructions.")
    return found


# Architectures reported by default, oldest to newest.
DEFAULT_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
FAMILY = {
    "sm_75": "Turing", "sm_80": "Ampere", "sm_86": "Ampere", "sm_89": "Ada Lovelace",
    "sm_90": "Hopper", "sm_90a": "Hopper", "sm_100": "Blackwell", "sm_100a": "Blackwell",
    "sm_120": "Blackwell", "sm_120a": "Blackwell",
}


# The two pipeline causes, spelled exactly as classify_miss returns them.
GRAMMAR_CAUSE = "pipeline: unsupported encoding/operand"
DISPATCH_CAUSE = "pipeline: dispatch collision (right form exists)"
GAP_KEYS = ("corpus_limited", "pipeline_limited", "grammar_limited", "dispatch_limited")


def _evaluate(codec: Codec, records: list,
              attribution: tuple[set, dict] | None = None) -> dict:
    """Coverage metrics for ``codec`` over held-out ``records``."""
    correct = claimed_wrong = unclaimed = symbolic = 0
    bucket: Counter = Counter()
    causes: Counter = Counter()
    for rec in records:
        sym = _symbolic_target(rec.asm)
        if sym:
            symbolic += 1
        out = codec.disassemble(rec.word)
        if out == rec.asm:
            correct += 1
            continue
        if out is not None:
            claimed_wrong += 1
        else:
            unclaimed += 1
        if attribution is not None:
            if sym:
                bucket["fundamental"] += 1
            else:
                pi = parse(rec.asm)
                sig = (pi.mnemonic, tuple(op.kind for op in pi.operands))
                cause, b = classify_miss(sig, out is not None, *attribution)
                bucket[b] += 1
                causes[cause] += 1
    total = len(records) or 1
    matchable = (len(records) - symbolic) or 1
    out_m = dict(
        test_insns=len(records), correct=correct, claimed_wrong=claimed_wrong,
        unclaimed=unclaimed, symbolic=symbolic,
        coverage_matchable=round(100 * correct / matchable, 1),
        claimed_wrong_pct=round(100 * claimed_wrong / total, 1),
        unclaimed_pct=round(100 * unclaimed / total, 1),
        symbolic_pct=round(100 * symbolic / total, 1),
    )
    if attribution is not None:
        # "grammar-limited" is the paper's term; dispatch collisions are reported apart.
        out_m.update(
            corpus_limited=bucket["corpus"], pipeline_limited=bucket["pipeline"],
            grammar_limited=causes[GRAMMAR_CAUSE], dispatch_limited=causes[DISPATCH_CAUSE],
            causes=dict(causes),
        )
        out_m.update(_gap_pcts(out_m, matchable))
    return out_m


def _gap_pcts(counts: dict, matchable: int) -> dict:
    """Gap counts as shares of matchable, so they sum with coverage to 100."""
    return {f"{k}_pct": round(100 * counts[k] / matchable, 1) for k in GAP_KEYS}


def _pool(per_domain: dict[str, dict]) -> dict:
    """Pool per-domain metrics by summing counts, never averaging percentages."""
    total = {k: sum(m[k] for m in per_domain.values())
             for k in ("test_insns", "correct", "claimed_wrong", "unclaimed", "symbolic")}
    n = total["test_insns"] or 1
    matchable = (total["test_insns"] - total["symbolic"]) or 1
    pooled = dict(
        **total,
        coverage_matchable=round(100 * total["correct"] / matchable, 1),
        claimed_wrong_pct=round(100 * total["claimed_wrong"] / n, 1),
        unclaimed_pct=round(100 * total["unclaimed"] / n, 1),
        symbolic_pct=round(100 * total["symbolic"] / n, 1),
    )
    if all("corpus_limited" in m for m in per_domain.values()):
        for k in GAP_KEYS:
            pooled[k] = sum(m[k] for m in per_domain.values())
        pooled.update(_gap_pcts(pooled, matchable))
        pooled["causes"] = {c: sum(m["causes"].get(c, 0) for m in per_domain.values())
                            for c in {c for m in per_domain.values() for c in m["causes"]}}
    return pooled


def _holdout_records(sm: str) -> dict[str, list]:
    """``domain -> instructions`` for every held-out corpus cached for ``sm``."""
    hits = sorted((ROOT / "corpus" / sm).glob(f"*__{HOLDOUT_NAME_PREFIX}*.json"))
    if not hits:
        raise SystemExit(
            f"no held-out corpora for {sm}: run `sweep`, or extract each "
            f"corpus/{HOLDOUT_DIR_PREFIX}<domain>/ with "
            f"`--sm {sm} --name {HOLDOUT_NAME_PREFIX}<domain>`")
    out: dict[str, list] = {}
    for p in hits:
        domain = p.stem.split(f"__{HOLDOUT_NAME_PREFIX}", 1)[1]
        out[domain] = Corpus.load(p).instructions
    return out


def _cubin_count(corpus: Corpus) -> int:
    """The cubin count from a corpus's provenance note."""
    return int(corpus.provenance.source.split(" cubins")[0].rsplit(" ", 1)[-1])


def _cached_corpus(sm: str, name: str) -> Corpus:
    """Load the cached ``corpus/<sm>/<sm>__toolkit-*__<name>.json``."""
    hits = sorted((ROOT / "corpus" / sm).glob(f"{sm}__toolkit-*__{name}.json"))
    if not hits:
        raise SystemExit(
            f"--no-extract: no cached corpus/{sm}/{sm}__toolkit-*__{name}.json. "
            f"Extract it first (drop --no-extract, or "
            f"`python -m scripts.cli extract <dir> --sm {sm} --name {name}`).")
    if len(hits) > 1:
        listing = "\n".join(f"  corpus/{sm}/{p.name}" for p in hits)
        raise SystemExit(
            f"--no-extract: {len(hits)} cached '{name}' corpora for {sm}, from different "
            f"toolkit versions — remove the stale one, encodings can differ:\n{listing}")
    corpus = Corpus.load(hits[0])
    print(f"  using cached {hits[0].name} ({len(corpus.instructions)} insns)", flush=True)
    return corpus


def _cached_holdout_domains(sm: str, domains: list[str] | None) -> list[str]:
    """Held-out domains found in ``corpus/<sm>/`` (for ``--no-extract``)."""
    found = sorted(p.stem.split(f"__{HOLDOUT_NAME_PREFIX}", 1)[1]
                   for p in (ROOT / "corpus" / sm).glob(f"*__{HOLDOUT_NAME_PREFIX}*.json"))
    if not found:
        raise SystemExit(
            f"--no-extract: no cached held-out corpora for {sm} "
            f"(corpus/{sm}/*__{HOLDOUT_NAME_PREFIX}<domain>.json). Run `sweep` with "
            "extraction once first.")
    if domains:
        missing = [d for d in domains if d not in found]
        if missing:
            raise SystemExit(f"--no-extract: {sm} has no cached holdout corpus for "
                             f"domain(s): {', '.join(missing)} (have: {', '.join(found)})")
        return list(domains)
    return found


def _extract_to(source: Path, sm: str, tk, *, name: str | None, reuse: bool,
                dedup: bool = True) -> Corpus:
    """Extract ``source`` into ``corpus/<sm>/``, or load it if ``reuse``."""
    out = corpus_path(sm, tk.toolkit_version, name=name)
    if reuse and out.exists():
        corpus = Corpus.load(out)
        print(f"  reusing {out.name} ({len(corpus.instructions)} insns)", flush=True)
        return corpus
    corpus = extract_corpus(source, sm, tk=tk, n_cubins=0, per_form_cap=0,
                            dedup=dedup, signature_of=_signature, progress=None)
    corpus.save(out)
    return corpus


def run_sweep(archs: list[str], *, min_samples: int = 2,
              domains: list[str] | None = None, reuse: bool = False,
              no_extract: bool = False) -> dict:
    """Extract, recover and evaluate each arch against every held-out domain."""
    tk = None if no_extract else detect()
    if tk is None and not no_extract:
        raise SystemExit("CUDA toolkit (cuobjdump/nvdisasm) not found; cannot extract "
                         "(pass --no-extract to measure against cached corpora)")
    if no_extract:
        print("--no-extract: using the corpora cached under corpus/<sm>/ as-is",
              flush=True)
    else:
        if not any(p.is_file() for p in BIN_RECOVER.glob("*")):
            raise SystemExit(f"{BIN_RECOVER.relative_to(ROOT)}/ holds no binaries; "
                             "nothing to recover from.")
        holdouts = holdout_dirs(domains)
        print(f"held-out domains: {', '.join(holdouts)}", flush=True)
    results: dict[str, dict] = {}
    for sm in archs:
        t0 = time.time()
        print(f"\n===== {sm} ({FAMILY.get(sm, '?')}) =====", flush=True)
        recovery = (_cached_corpus(sm, RECOVER_NAME) if no_extract else
                    _extract_to(BIN_RECOVER, sm, tk, name=RECOVER_NAME, reuse=reuse,
                                dedup=True))
        cubins = _cubin_count(recovery)
        recovery_insns = len(recovery.instructions)
        print(f"  {cubins} cubins, {recovery_insns} recovery insns", flush=True)

        report = recover_corpus(recovery, min_samples=min_samples)
        tables = [form_to_table(f, sm, report.toolkit_version) for f in report.forms]
        codec = Codec([FormTable.from_json(t) for t in tables])
        rt = roundtrip(codec, recovery)
        ok = {fid for fid, r in rt.per_form.items() if r.ok}

        tdir = ROOT / "tables" / sm
        tdir.mkdir(parents=True, exist_ok=True)
        for old in tdir.glob("*.json"):
            old.unlink()
        for f, tbl in zip(report.forms, tables):
            if f.form_id in ok:
                (tdir / f"{f.form_id}.json").write_text(json.dumps(tbl, indent=2) + "\n")
        # same sidecar `recover` writes
        cov_report, _ = build_coverage_report(sm, recovery, report, rt, ok)
        (tdir / "_coverage.json").write_text(json.dumps(cov_report, indent=2) + "\n")
        print(f"  recovered {len(report.forms)} forms; emitted {len(ok)} clean; "
              f"{len(report.collisions)} collisions", flush=True)

        eval_codec = Codec([FormTable.from_json(t) for f, t in zip(report.forms, tables)
                            if f.form_id in ok])
        recovery.instructions = []   # free memory before loading held-out corpora
        per_domain: dict[str, dict] = {}
        arch_domains = (_cached_holdout_domains(sm, domains) if no_extract
                        else list(holdouts))
        for domain in arch_domains:
            if no_extract:
                test = _cached_corpus(sm, f"{HOLDOUT_NAME_PREFIX}{domain}")
            else:
                # held-out corpora keep duplicates; recovery corpora do not
                test = _extract_to(holdouts[domain], sm, tk,
                                   name=f"{HOLDOUT_NAME_PREFIX}{domain}", reuse=reuse,
                                   dedup=False)
            if not test.instructions:
                where = (f"corpus/{sm}/*__{HOLDOUT_NAME_PREFIX}{domain}.json" if no_extract
                         else f"{holdouts[domain].relative_to(ROOT)}/")
                raise SystemExit(
                    f"{where} yielded no {sm} instructions — it holds no "
                    f"cubins for this arch. Rebuild it with a {sm} -gencode, or exclude "
                    f"the domain with --domains.")
            m = _evaluate(eval_codec, test.instructions)
            per_domain[domain] = dict(cubins=_cubin_count(test), **m)
            print(f"  {domain:9} {m['test_insns']:>9,} insns from "
                  f"{per_domain[domain]['cubins']:>4} cubins -> "
                  f"coverage(matchable)={m['coverage_matchable']:5.1f}%  "
                  f"wrong={m['claimed_wrong']}  unclaimed={m['unclaimed']}", flush=True)

        results[sm] = dict(
            family=FAMILY.get(sm, "?"), cubins=cubins,
            recovery_insns=recovery_insns,
            forms_recovered=len(report.forms), forms_emitted=len(ok),
            collisions=len(report.collisions), elapsed_s=round(time.time() - t0, 1),
            holdouts=per_domain, pooled=_pool(per_domain))
        print(f"  pooled coverage(matchable)={results[sm]['pooled']['coverage_matchable']}%"
              f"  ({results[sm]['elapsed_s']}s)", flush=True)
    return results


AVERAGE_KEY = "average"


def cross_matrix(archs: list[str], domains: list[str] | None = None, *,
                 average: bool = False) -> tuple[dict, dict]:
    """Run each arch's tables on each arch's held-out corpora."""
    codecs = {a: Codec.load_dir(ROOT / "tables" / a) for a in archs}
    for a in archs:
        if not codecs[a].forms:
            raise SystemExit(f"no tables for {a} (run `sweep` first)")
    by_arch = {a: _holdout_records(a) for a in archs}
    all_domains = sorted({d for per in by_arch.values() for d in per})
    if domains:
        missing = [d for d in domains if d not in all_domains]
        if missing:
            raise SystemExit(f"no cached holdout corpus for domain(s): "
                             f"{', '.join(missing)} (have: {', '.join(all_domains)})")
        all_domains = domains
    for a in archs:
        gaps = [d for d in all_domains if d not in by_arch[a]]
        if gaps:
            raise SystemExit(f"{a} has no held-out corpus for domain(s): "
                             f"{', '.join(gaps)} — run `sweep {a}` first")

    matrices: dict[str, dict[str, dict[str, float]]] = {}
    meta: dict[str, dict] = {}
    # exact counts, so --average pools counts rather than rounded percentages
    correct_counts: dict[str, dict[str, dict[str, int]]] = {}
    for domain in all_domains:
        print(f"\n########## holdout: {domain} ##########", flush=True)
        matrices[domain] = {}
        meta[domain] = {}
        correct_counts[domain] = {}
        for corpus_arch in archs:
            recs = by_arch[corpus_arch][domain]
            matchable = sum(1 for r in recs if not _symbolic_target(r.asm)) or 1
            meta[domain][corpus_arch] = dict(test_insns=len(recs), matchable=matchable)
            matrices[domain][corpus_arch] = {}
            correct_counts[domain][corpus_arch] = {}
            print(f"\ncorpus {corpus_arch}: {len(recs)} test insns "
                  f"({matchable} matchable)", flush=True)
            for tables_arch in archs:
                t0 = time.time()
                codec = codecs[tables_arch]
                correct = sum(1 for r in recs if codec.disassemble(r.word) == r.asm)
                cov = round(100 * correct / matchable, 1)
                matrices[domain][corpus_arch][tables_arch] = cov
                correct_counts[domain][corpus_arch][tables_arch] = correct
                print(f"  tables {tables_arch:7} -> {cov:5.1f}%  "
                      f"({correct}/{matchable}, {time.time() - t0:.0f}s)", flush=True)
    if not average:
        return matrices, meta
    return _average_matrix(archs, all_domains, correct_counts, meta)


def _average_matrix(archs: list[str], all_domains: list[str],
                    correct_counts: dict[str, dict[str, dict[str, int]]],
                    meta: dict[str, dict]) -> tuple[dict, dict]:
    """Pool per-domain matrices into one, keyed by ``AVERAGE_KEY``."""
    avg_matrix: dict[str, dict[str, float]] = {}
    avg_meta: dict[str, dict] = {}
    for corpus_arch in archs:
        matchable_sum = sum(meta[d][corpus_arch]["matchable"] for d in all_domains)
        test_insns_sum = sum(meta[d][corpus_arch]["test_insns"] for d in all_domains)
        avg_meta[corpus_arch] = dict(test_insns=test_insns_sum, matchable=matchable_sum)
        avg_matrix[corpus_arch] = {}
        for tables_arch in archs:
            correct_sum = sum(correct_counts[d][corpus_arch][tables_arch]
                              for d in all_domains)
            avg_matrix[corpus_arch][tables_arch] = round(
                100 * correct_sum / (matchable_sum or 1), 1)
    return {AVERAGE_KEY: avg_matrix}, {AVERAGE_KEY: avg_meta}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = dict(nargs="*", default=DEFAULT_ARCHS, metavar="sm",
                  help="architectures (default: the six well-sampled ones)")

    domains_arg = dict(nargs="*", default=None, metavar="domain", dest="domains",
                       help="held-out domains to use (default: every "
                            f"corpus/{HOLDOUT_DIR_PREFIX}<domain>/ found)")

    sp = sub.add_parser("sweep", help="extract+recover+evaluate each arch against every "
                                      "held-out domain (writes corpus/ & tables/)")
    sp.add_argument("archs", **common)
    sp.add_argument("--min-samples", type=int, default=2)
    sp.add_argument("--domains", **domains_arg)
    sp.add_argument("--reuse-corpora", action="store_true", dest="reuse",
                    help="skip extraction where the corpus json already exists — only "
                         "valid if the source directories have not changed since")
    sp.add_argument("--no-extract", action="store_true", dest="no_extract",
                    help="the corpora are already extracted: skip extraction entirely, "
                         "read corpus/<sm>/ as-is (no toolkit and no corpus/bin_* "
                         "needed) and fail if one is missing")

    mp = sub.add_parser("matrix", help="cross-arch disassembly matrix per held-out "
                                       "domain (reads existing tables/ & corpus/)")
    mp.add_argument("archs", **common)
    mp.add_argument("--domains", **domains_arg)
    mp.add_argument("--average", action="store_true",
                    help="pool all held-out domains into a single matrix (sums raw "
                         "correct/matchable counts across domains, then recomputes the "
                         "percentage — never averages the per-domain percentages) "
                         "instead of reporting one matrix per domain")

    args = ap.parse_args(argv)
    if args.cmd == "sweep":
        results = run_sweep(args.archs, min_samples=args.min_samples,
                            domains=args.domains, reuse=args.reuse,
                            no_extract=args.no_extract)
        out = RESULTS / "coverage_sweep.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nwrote {out}")
    else:
        matrices, meta = cross_matrix(args.archs, args.domains, average=args.average)
        out = RESULTS / "coverage_matrix.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(archs=args.archs, domains=list(matrices),
                                       meta=meta, matrices=matrices), indent=2) + "\n")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
