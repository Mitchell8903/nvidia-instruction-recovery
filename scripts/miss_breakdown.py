"""Per-mnemonic breakdown of held-out misses."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.cli import ROOT
from scripts.codec import Codec, FormTable
from scripts.coverage import HOLDOUT_NAME_PREFIX, _symbolic_target
from scripts.records import Corpus

ARCHES = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]


def _codec_for(sm: str) -> Codec:
    """Every table in ``tables/<sm>/`` except the ``_coverage.json`` sidecar."""
    tdir = ROOT / "tables" / sm
    return Codec([FormTable.from_json(json.loads(p.read_text()))
                  for p in sorted(tdir.glob("*.json")) if p.name != "_coverage.json"])


def _mnemonic(asm: str) -> str:
    """The mnemonic, without any predicate guard."""
    head = asm.split(" ", 2)
    return head[1] if asm.startswith("@") else head[0]


def breakdown(sm: str, domain: str, corpus: Corpus, codec: Codec) -> dict:
    """Miss counts per mnemonic for one held-out corpus, raw and deduplicated."""
    raw: Counter = Counter()          # misses as they occur
    distinct: dict[str, set] = {}     # unique (asm, word) misses
    kinds: dict[str, Counter] = {}    # unclaimed / wrong / symbolic
    n_raw = n_distinct = 0
    seen: set[tuple[str, int]] = set()
    for rec in corpus.instructions:
        out = codec.disassemble(rec.word)
        if out == rec.asm:
            continue
        m = _mnemonic(rec.asm)
        raw[m] += 1
        distinct.setdefault(m, set()).add((rec.asm, rec.word))
        kind = ("symbolic" if _symbolic_target(rec.asm)
                else "wrong" if out is not None else "unclaimed")
        kinds.setdefault(m, Counter())[kind] += 1
        n_raw += 1
        if (rec.asm, rec.word) not in seen:
            seen.add((rec.asm, rec.word))
            n_distinct += 1
    rows = []
    for m, n in raw.most_common():
        d = len(distinct[m])
        rows.append(dict(mnemonic=m, raw=n, distinct=d, repetition=round(n / d, 1),
                         kinds=dict(kinds[m]),
                         share_of_raw_misses=round(100 * n / (n_raw or 1), 1)))
    return dict(sm=sm, domain=domain, test_insns=len(corpus.instructions),
                misses_raw=n_raw, misses_distinct=n_distinct,
                overall_repetition=round(n_raw / (n_distinct or 1), 2), rows=rows)


def markdown(reports: list[dict], top: int) -> str:
    """One table per (arch, domain), most-costly mnemonic first."""
    out: list[str] = []
    for r in reports:
        out.append(f"\n### {r['sm']} / {r['domain']} — {r['misses_raw']:,} missed "
                   f"instructions from {r['misses_distinct']:,} distinct encodings "
                   f"({r['overall_repetition']}x)\n")
        out.append("| mnemonic | misses (real) | distinct | repetition | % of misses | kind |")
        out.append("|---|---:|---:|---:|---:|---|")
        for row in r["rows"][:top]:
            kind = ", ".join(f"{k} {v:,}" for k, v in sorted(row["kinds"].items()))
            out.append(f"| `{row['mnemonic']}` | {row['raw']:,} | {row['distinct']:,} "
                       f"| {row['repetition']}x | {row['share_of_raw_misses']}% | {kind} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archs", nargs="*", default=ARCHES)
    ap.add_argument("--domains", nargs="*", default=None,
                    help="default: every domain cached for the arch")
    ap.add_argument("--top", type=int, default=12, help="mnemonics per table (default 12)")
    ap.add_argument("--out", default=str(ROOT / "results" / "miss_breakdown.json"))
    args = ap.parse_args(argv)

    reports: list[dict] = []
    for sm in args.archs:
        codec = _codec_for(sm)
        for p in sorted((ROOT / "corpus" / sm).glob(f"*__{HOLDOUT_NAME_PREFIX}*.json")):
            domain = p.stem.split(f"__{HOLDOUT_NAME_PREFIX}", 1)[1]
            if args.domains and domain not in args.domains:
                continue
            corpus = Corpus.load(p)
            print(f"{sm}/{domain}: {len(corpus.instructions):,} insns "
                  f"(deduplicated={corpus.provenance.deduplicated})", flush=True)
            reports.append(breakdown(sm, domain, corpus, codec))
            del corpus
    Path(args.out).write_text(json.dumps(reports, indent=2) + "\n")
    print(markdown(reports, args.top))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
