"""Corpus-composition ablation: which recovery sources buy coverage."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts.cli import ROOT, _signature
from scripts.codec import Codec, FormTable, roundtrip
from scripts.coverage import FAMILY, _evaluate, _holdout_records, _pool
from scripts.oracle import corpus_path, detect, extract_corpus
from scripts.records import Corpus
from scripts.recover import form_to_table, recover_corpus

BIN_RECOVER = ROOT / "corpus" / "bin_recover"
ABLATE_DIR_PREFIX = "bin_ablate_"
ABLATE_NAME_PREFIX = "ablate_"
RECOVER_NAME = "recover"

# composition -> its binaries in corpus/bin_recover/, in table order.
COMPOSITIONS: dict[str, tuple[str, ...]] = {
    "real": ("torch_cuda.so",),
    "synth": ("synth_kernels.so",),
    "real_synth": ("torch_cuda.so", "synth_kernels.so"),
    "full": ("torch_cuda.so", "synth_kernels.so", "target_kernels.so"),
}
FULL = "full"   # read directly from the sweep's __recover corpus, never re-extracted

# Row labels: long for the composition-major layout, short for the arch-major one.
ROW_LABEL = {
    "real": "Real-world only",
    "synth": "Synthetic only",
    "real_synth": "Real-world + synthetic",
    "full": "Real-world + synthetic + targeted (full)",
}
SHORT_LABEL = {
    "real": "Real-world only",
    "synth": "Synthetic only",
    "real_synth": "Real + synth",
    "full": "Real + synth + targeted",
}

DEFAULT_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
RESULTS_JSON = ROOT / "results" / "ablation_results.json"


def link_dirs(compositions: list[str]) -> dict[str, Path]:
    """Create ``corpus/bin_ablate_<composition>/`` with symlinks to its binaries."""
    out: dict[str, Path] = {}
    for comp in compositions:
        if comp == FULL:
            continue
        d = ROOT / "corpus" / f"{ABLATE_DIR_PREFIX}{comp}"
        d.mkdir(parents=True, exist_ok=True)
        want = set(COMPOSITIONS[comp])
        for stale in d.iterdir():
            if stale.name not in want:
                stale.unlink()
        for name in sorted(want):
            src = BIN_RECOVER / name
            if not src.is_file():
                raise SystemExit(
                    f"missing {src.relative_to(ROOT)} — build it first "
                    f"(corpus/src_synth/build.sh, corpus/src_targeted/build.sh) or drop "
                    f"the '{comp}' composition with --compositions")
            link = d / name
            if not link.is_symlink() and not link.exists():
                os.symlink(src, link)
        out[comp] = d
    return out


def prepare(archs: list[str], compositions: list[str], *, dry_run: bool = False) -> int:
    tk = detect()
    if tk is None and not dry_run:
        raise SystemExit("CUDA toolkit (cuobjdump/nvdisasm) not found; cannot extract")
    toolkit = tk.toolkit_version if tk else "unknown"
    dirs = link_dirs(compositions)
    for comp, d in dirs.items():
        print(f"{d.relative_to(ROOT)}/ -> {', '.join(COMPOSITIONS[comp])}", flush=True)

    made = skipped = 0
    for sm in archs:
        print(f"\n===== {sm} =====", flush=True)
        for comp in compositions:
            if comp == FULL:
                target = corpus_path(sm, toolkit, name=RECOVER_NAME)
                have = "have" if target.exists() else "MISSING — run `coverage sweep`;"
                print(f"  {comp:11} {have} {target.name} (the sweep's recovery corpus, "
                      f"used as-is)", flush=True)
                continue
            out = corpus_path(sm, toolkit, name=f"{ABLATE_NAME_PREFIX}{comp}")
            if out.exists():
                n = len(Corpus.load(out).instructions)
                print(f"  {comp:11} have {out.name} ({n:,} insns)", flush=True)
                skipped += 1
                continue
            if dry_run:
                print(f"  {comp:11} WOULD extract {dirs[comp].name}/ -> {out.name}",
                      flush=True)
                continue
            print(f"  {comp:11} extracting {dirs[comp].name}/ ...", flush=True)
            corpus = extract_corpus(dirs[comp], sm, tk=tk, n_cubins=0, per_form_cap=0,
                                    signature_of=_signature, progress=print)
            if not corpus.instructions:
                raise SystemExit(
                    f"{dirs[comp].relative_to(ROOT)}/ yielded no {sm} instructions — "
                    f"it holds no cubins for this arch.")
            corpus.save(out)
            print(f"  {comp:11} wrote {out.name} "
                  f"({len(corpus.instructions):,} insns, "
                  f"{out.stat().st_size / 1e6:.0f} MB, {corpus.provenance.source})",
                  flush=True)
            made += 1
    print(f"\n{made} corpora extracted, {skipped} already cached", flush=True)
    return 0


def ablate_corpus(sm: str, comp: str) -> tuple[Corpus, Path]:
    """Load one composition's corpus (``full`` is the ``__recover`` corpus)."""
    stem = RECOVER_NAME if comp == FULL else f"{ABLATE_NAME_PREFIX}{comp}"
    hits = sorted((ROOT / "corpus" / sm).glob(f"{sm}__toolkit-*__{stem}.json"))
    if not hits:
        hint = ("run `coverage sweep` first — the full composition is the sweep's own "
                "recovery corpus" if comp == FULL else f"run `ablate prepare {sm}` first")
        raise SystemExit(
            f"no {comp} corpus for {sm}: expected corpus/{sm}/{sm}__toolkit-*__"
            f"{stem}.json — {hint}")
    if len(hits) > 1:
        listing = "\n".join(f"  corpus/{sm}/{p.name}" for p in hits)
        raise SystemExit(f"{len(hits)} '{comp}' corpora for {sm} from different toolkit "
                         f"versions — remove the stale one:\n{listing}")
    return Corpus.load(hits[0]), hits[0]


def _cell(corpus: Corpus, sm: str, holdouts: dict[str, list], min_samples: int) -> dict:
    """Recover from one corpus and evaluate it on every held-out domain."""
    report = recover_corpus(corpus, min_samples=min_samples)
    tables = [form_to_table(f, sm, report.toolkit_version) for f in report.forms]
    rt = roundtrip(Codec([FormTable.from_json(t) for t in tables]), corpus)
    ok = {fid for fid, r in rt.per_form.items() if r.ok}
    codec = Codec([FormTable.from_json(t) for f, t in zip(report.forms, tables)
                   if f.form_id in ok])
    attribution = (
        {(f.mnemonic, f.operand_kinds) for f in report.forms if f.form_id in ok},
        {(s.mnemonic, s.operand_kinds): s.reason for s in report.skipped},
    )
    per_domain = {d: _evaluate(codec, recs, attribution) for d, recs in holdouts.items()}
    return dict(
        recovery_insns=len(corpus.instructions), forms_recovered=len(report.forms),
        forms_emitted=len(ok), collisions=len(report.collisions),
        holdouts=per_domain, pooled=_pool(per_domain))


def run(archs: list[str], compositions: list[str], *, min_samples: int = 2,
        resume: bool = True) -> dict:
    """Recover and evaluate every (composition, arch) cell, saving after each."""
    results: dict = {}
    if resume and RESULTS_JSON.exists():
        results = json.loads(RESULTS_JSON.read_text()).get("cells", {})
        if results:
            print(f"resuming: {len(results)} cells already done", flush=True)

    def save() -> None:
        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_JSON.write_text(json.dumps(
            dict(archs=archs, compositions=compositions, min_samples=min_samples,
                 cells=results), indent=2) + "\n")

    for sm in archs:
        todo = [c for c in compositions if f"{c}/{sm}" not in results]
        if not todo:
            print(f"\n===== {sm}: all {len(compositions)} cells cached =====", flush=True)
            continue
        print(f"\n===== {sm} =====", flush=True)
        holdouts = _holdout_records(sm)
        print("  held-out: " + ", ".join(f"{d} {len(r):,}" for d, r in holdouts.items()),
              flush=True)
        for comp in todo:
            t0 = time.time()
            corpus, path = ablate_corpus(sm, comp)
            print(f"  {comp:11} {len(corpus.instructions):>9,} insns from {path.name}",
                  flush=True)
            cell = _cell(corpus, sm, holdouts, min_samples)
            cell.update(composition=comp, sm=sm, corpus=path.name,
                        corpus_source=corpus.provenance.source,
                        elapsed_s=round(time.time() - t0, 1))
            results[f"{comp}/{sm}"] = cell
            save()
            pooled = cell["pooled"]["coverage_matchable"]
            gap = (f"  corpus-limited {cell['pooled']['corpus_limited_pct']}%, "
                   f"pipeline-limited {cell['pooled']['pipeline_limited_pct']}%")
            by_domain = ", ".join(f"{d} {m['coverage_matchable']}"
                                  for d, m in cell["holdouts"].items())
            print(f"  {comp:11} forms {cell['forms_emitted']}/{cell['forms_recovered']} "
                  f"-> coverage(matchable)={pooled:5.1f}%  ({by_domain})"
                  f"{gap}  [{cell['elapsed_s']}s]", flush=True)
        del holdouts
    return results


# --metrics name -> (key in the pooled metrics, short header, long header)
METRICS: dict[str, tuple[str, str, str]] = {
    "coverage": ("coverage_matchable", "Cov.", "Coverage"),
    "corpus": ("corpus_limited_pct", "Corp.", "Corpus-limited"),
    "pipeline": ("pipeline_limited_pct", "Pipe.", "Pipeline-limited"),
    "grammar": ("grammar_limited_pct", "Gram.", "Grammar-limited"),
    "dispatch": ("dispatch_limited_pct", "Disp.", "Dispatch-limited"),
}


def _value(results: dict, comp: str, sm: str, metric: str) -> float | None:
    cell = results.get(f"{comp}/{sm}")
    return None if not cell else cell["pooled"].get(METRICS[metric][0])


TABLE_JSON = ROOT / "results" / "ablation_table.json"


def table_json(results: dict, archs: list[str], compositions: list[str],
               layout: str, metrics: list[str]) -> dict:
    """The ablation table as data, in ``arch`` or ``metric`` layout."""
    rows: list[dict] = []
    if layout == "arch":
        for sm in archs:
            for comp in compositions:
                cell = results.get(f"{comp}/{sm}") or {}
                p = cell.get("pooled", {})
                rows.append({
                    "arch": sm, "family": FAMILY.get(sm),
                    "composition": comp, "label": SHORT_LABEL[comp],
                    "recovery_insns": cell.get("recovery_insns"),
                    "corpus_limited": p.get("corpus_limited"),
                    "corpus_limited_pct": p.get("corpus_limited_pct"),
                    "grammar_limited": p.get("grammar_limited"),
                    "grammar_limited_pct": p.get("grammar_limited_pct"),
                    "coverage_matchable": p.get("coverage_matchable"),
                })
    else:
        for comp in compositions:
            rows.append({
                "composition": comp, "label": ROW_LABEL[comp],
                "values": {sm: {m: _value(results, comp, sm, m) for m in metrics}
                           for sm in archs},
            })
    out = {"layout": layout, "archs": archs, "compositions": compositions, "rows": rows}
    if layout == "metric":
        out["metrics"] = metrics
    return out


LAYOUT_HELP = ("'arch': one row per (architecture, composition) with the gap "
               "decomposition across the columns, as the paper lays it out "
               "(default). 'metric': compositions as rows, architectures as "
               "columns, showing --metrics")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("prepare", help="build one recovery corpus per composition "
                                        "per architecture (resumable)")
    sp.add_argument("archs", nargs="*", default=DEFAULT_ARCHS, metavar="sm",
                    help="architectures (default: the six well-sampled ones)")
    sp.add_argument("--compositions", nargs="*", default=list(COMPOSITIONS),
                    choices=list(COMPOSITIONS), metavar="name",
                    help=f"default: {' '.join(COMPOSITIONS)}")
    sp.add_argument("--dry-run", action="store_true",
                    help="say what would be extracted, touch nothing")

    rp = sub.add_parser("run", help="recover from each ablation corpus and evaluate it "
                                    "on the held-out domains (resumable; no toolkit, "
                                    "and tables/ is left alone)")
    rp.add_argument("archs", nargs="*", default=DEFAULT_ARCHS, metavar="sm",
                    help="architectures (default: the six well-sampled ones)")
    rp.add_argument("--compositions", nargs="*", default=list(COMPOSITIONS),
                    choices=list(COMPOSITIONS), metavar="name",
                    help=f"default: {' '.join(COMPOSITIONS)}")
    rp.add_argument("--min-samples", type=int, default=2,
                    help="passed through to recovery (default 2, as in `coverage sweep`)")
    rp.add_argument("--layout", choices=("arch", "metric"), default="arch",
                    help=LAYOUT_HELP)
    rp.add_argument("--metrics", nargs="+", default=["coverage"], choices=list(METRICS),
                    metavar="m", help="metrics to print per cell (default: coverage). "
                                      f"choices: {' '.join(METRICS)} — all are shares of "
                                      "matchable, and all three are always stored in "
                                      "the JSON regardless of what is printed")
    rp.add_argument("--no-resume", action="store_false", dest="resume",
                    help="recompute every cell instead of keeping the ones already in "
                         f"{RESULTS_JSON.name}")

    tp = sub.add_parser("table", help=f"rebuild the table view from {RESULTS_JSON.name} "
                                      "without recomputing anything")
    tp.add_argument("archs", nargs="*", default=DEFAULT_ARCHS, metavar="sm")
    tp.add_argument("--compositions", nargs="*", default=list(COMPOSITIONS),
                    choices=list(COMPOSITIONS), metavar="name")
    tp.add_argument("--layout", choices=("arch", "metric"), default="arch",
                    help=LAYOUT_HELP)
    tp.add_argument("--metrics", nargs="+", default=["coverage"], choices=list(METRICS),
                    metavar="m", help="metrics to print per cell (default: coverage)")

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        return prepare(args.archs, args.compositions, dry_run=args.dry_run)
    if args.cmd == "run":
        results = run(args.archs, args.compositions, min_samples=args.min_samples,
                      resume=args.resume)
    else:
        if not RESULTS_JSON.exists():
            raise SystemExit(f"no {RESULTS_JSON.name}; run `ablate run` first")
        results = json.loads(RESULTS_JSON.read_text())["cells"]
    table = table_json(results, args.archs, args.compositions, args.layout, args.metrics)
    TABLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    TABLE_JSON.write_text(json.dumps(table, indent=2) + "\n")
    print(f"\nwrote {TABLE_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
