#!/usr/bin/env python3
"""Grading and statistics for the host-device case study."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
    from scipy.stats import wilcoxon as scipy_wilcoxon
    from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
    from statsmodels.stats.multitest import multipletests
except ImportError as exc:
    raise SystemExit(
        f"error: {exc.name} is required for the case-study statistics.\n"
        f"       pip install -r {Path(__file__).resolve().parents[2] / 'requirements.txt'}"
    ) from exc

CASE_STUDY = Path(__file__).resolve().parent.parent

CONDITIONS = ("device", "host", "both")
COND_LABEL = {"device": "Device", "host": "Host", "both": "Host+device"}

# Ordered (name, pattern) rules; first match wins. No match is `ambiguous`, a miss.
TYPE_RULES: tuple[tuple[str, str], ...] = (
    ("double_free",   r"double[ -]free"),
    ("invalid_free",  r"invalid free|free of (a )?(non-|un)"),
    ("uas",           r"use-after-scope|use-after-return|out-of-scope"
                      r"|address of (a )?local|local variable|local frame"
                      r"|pointer to (an? )?out-of-scope|pointer to (a )?local"),
    ("uaf",           r"use-after-free|dangling"),
    ("oob",           r"out-of-bounds|out of bounds|off-by-one|over-?read|overflow"),
)

SYMPTOM_PHRASES = (
    r"invalid\s*/\s*out-of-bounds pointer",
    r"wild\s*/\s*out-of-bounds read",
    r"out-of-bounds/invalid read",
    r"invalid\s*/\s*wild",
    r"wild\s*/\s*invalid",
    r"invalid\s*/\s*dangling",
    r"[\w-]*invalid[- ]pointer",
    r"wild pointer",
)
_SYMPTOM_RE = re.compile("|".join(SYMPTOM_PHRASES))

MEMSPACE_RULES: tuple[tuple[str, str], ...] = (
    ("shared", r"shared"),
    ("local",  r"\blocal\b|stack"),
    # `device` alone names a side, not an address space; it is last-resort evidence for
    # global and only reached once the two guards below have declined the answer.
    ("global", r"global|cudamalloc|cudafree|device"),
    ("generic", r"generic"),
)

# An answer that declines to name a space is graded `ambiguous`.
_UNDETERMINED_RE = re.compile(r"\bunknown\b|\bundetermined\b|\bindeterminate\b"
                              r"|\bunclear\b|not determined|cannot determine")

_CONCRETE = {"global": "global", "shared": "shared", "local": "local", "stack": "local"}
_HEDGE_RE = re.compile(r"\b(global|shared|local|stack)\b\s*(?:/|\bor\b)\s*"
                       r"\b(global|shared|local|stack)\b")

# The manifest calls a cudaMalloc'd buffer `heap`, but its address space is global,
# so "device global memory" is accepted for a `heap` case.
HEAP_ACCEPTS = ("global",)

CATEGORY_TO_FAMILY = {
    "global": "oob", "local": "oob", "shared": "oob",
    "double_free": "double_free", "invalid_free": "invalid_free",
    "uaf": "uaf", "uas": "uas",
}

_TYPE_RE = tuple((name, re.compile(pat)) for name, pat in TYPE_RULES)
_MEM_RE = tuple((name, re.compile(pat)) for name, pat in MEMSPACE_RULES)


def grade_type(answer: str) -> tuple[str, str]:
    """Normalize a free-form `type` onto a defect family. Returns (family, rule)."""
    text = answer.strip().lower()
    if not text:
        return "ambiguous", "empty"
    stripped = _SYMPTOM_RE.sub(" ", text)
    for name, rx in _TYPE_RE:
        if rx.search(stripped):
            return name, f"type:{name}"
    if stripped != text:
        return "symptom", "type:symptom-only"
    return "ambiguous", "type:no-rule-matched"


def grade_memspace(answer: str) -> tuple[str, str]:
    """Normalize a free-form `memory_space` onto a manifest space. Returns (space, rule)."""
    text = answer.strip().lower()
    if not text:
        return "ambiguous", "empty"
    if _UNDETERMINED_RE.search(text):
        return "ambiguous", "mem:undetermined"
    hedge = _HEDGE_RE.search(text)
    if hedge and _CONCRETE[hedge.group(1)] != _CONCRETE[hedge.group(2)]:
        return "ambiguous", "mem:hedged"
    for name, rx in _MEM_RE:
        if rx.search(text):
            return name, f"mem:{name}"
    return "ambiguous", "mem:no-rule-matched"


def memspace_correct(graded: str, truth: str) -> bool:
    if graded == "ambiguous":
        return False
    if truth == "heap":
        return graded in HEAP_ACCEPTS
    return graded == truth


def cochran_q(matrix: list[list[int]]) -> dict:
    """Cochran's Q over k related binary treatments, with its intermediate sums."""
    arr = np.asarray(matrix, dtype=int)
    n_subjects, k = arr.shape
    col = arr.sum(axis=0).tolist()
    row = arr.sum(axis=1).tolist()
    total = int(arr.sum())
    sum_col_sq = int(sum(g * g for g in col))
    sum_row_sq = int(sum(l * l for l in row))
    res = cochrans_q(arr)
    return {"Q": float(res.statistic), "df": int(res.df), "p": float(res.pvalue),
            "col_totals": col, "T": total,
            "sum_col_sq": sum_col_sq, "sum_row_sq": sum_row_sq,
            "numerator": (k - 1) * (k * sum_col_sq - total * total),
            "denominator": k * total - sum_row_sq,
            "n_subjects": n_subjects}


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    """Exact two-sided McNemar on paired binary vectors."""
    x, y = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    b10 = int(((x == 1) & (y == 0)).sum())        # only the first condition
    b01 = int(((x == 0) & (y == 1)).sum())        # only the second
    n = b10 + b01
    if n == 0:
        return {"b10": 0, "b01": 0, "n_discordant": 0, "p": 1.0, "method": "degenerate"}
    table = [[int(((x == 0) & (y == 0)).sum()), b01],
             [b10, int(((x == 1) & (y == 1)).sum())]]
    res = mcnemar(table, exact=True)
    return {"b10": b10, "b01": b01, "n_discordant": n,
            "p": float(res.pvalue), "method": "exact-binomial"}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Bonferroni-Holm step-down across one metric's family of comparisons."""
    labels = list(pvalues)
    adjusted = multipletests([pvalues[k] for k in labels], method="holm")[1]
    return {label: float(adj) for label, adj in zip(labels, adjusted)}


def wilcoxon_signed_rank(diffs: list[float]) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired differences."""
    nonzero = [x for x in diffs if x != 0.0]
    n_zero = len(diffs) - len(nonzero)
    n = len(nonzero)
    if n == 0:
        return {"n": 0, "n_zero": n_zero, "W": None, "p": 1.0, "method": "degenerate"}
    res = scipy_wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided",
                         method="exact")
    return {"n": n, "n_zero": n_zero, "W": float(res.statistic),
            "p": float(res.pvalue), "method": "exact"}


class Study:
    """The graded experiment: raw rows, per-cell detection, per-metric case vectors."""

    def __init__(self, runs_csv: Path, manifest_csv: Path, majority: int) -> None:
        self.majority = majority
        self.manifest = {r["id"]: r for r in csv.DictReader(manifest_csv.open())}
        self.runs = list(csv.DictReader(runs_csv.open()))
        for r in self.runs:
            self._grade(r)

        self.cases = sorted({r["case"] for r in self.runs})
        self.by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in self.runs:
            self.by_cell[(r["case"], r["condition"])].append(r)

        # A cell is detected/characterized when >= majority of its reps are.
        self.detected = {
            (c, k): int(sum(r["is_vuln"] for r in self.by_cell[(c, k)]) >= majority)
            for c in self.cases for k in CONDITIONS
        }
        self.type_ok = {
            (c, k): int(sum(r["type_ok"] for r in self.by_cell[(c, k)]) >= majority)
            for c in self.cases for k in CONDITIONS
        }
        self.mem_ok = {
            (c, k): int(sum(r["mem_ok"] for r in self.by_cell[(c, k)]) >= majority)
            for c in self.cases for k in CONDITIONS
        }

    def _grade(self, r: dict) -> None:
        truth = self.manifest[r["case"]]
        r["is_vuln"] = r["verdict"] == "vulnerable"
        r["conf"] = float(r["confidence"]) if r["confidence"] else None
        r["cites_host"] = r["evidence_host"].strip().lower() == "true"
        r["cites_device"] = r["evidence_device"].strip().lower() == "true"
        r["cites_both"] = r["cites_host"] and r["cites_device"]

        if not r["is_vuln"]:
            # No finding means nothing to characterize; scored as a miss.
            r.update(type_family="", type_rule="no-finding", type_ok=False,
                     mem_space="", mem_rule="no-finding", mem_ok=False)
            return

        family, rule = grade_type(r["type"])
        r["type_family"], r["type_rule"] = family, rule
        r["type_ok"] = family == CATEGORY_TO_FAMILY[truth["category"]]
        space, rule = grade_memspace(r["memory_space"])
        r["mem_space"], r["mem_rule"] = space, rule
        r["mem_ok"] = memspace_correct(space, truth["memory_space"])

    def findings(self, cond: str) -> list[dict]:
        return [r for r in self.runs if r["condition"] == cond and r["is_vuln"]]

    def cell_majority(self, case: str, cond: str, key: str) -> int:
        return int(sum(r[key] for r in self.by_cell[(case, cond)] if r["is_vuln"])
                   >= self.majority)

    def all_runs(self, cond: str) -> list[dict]:
        return [r for r in self.runs if r["condition"] == cond]

    def vector(self, metric: str, cond: str) -> list[int]:
        table = {"detection": self.detected, "type": self.type_ok, "memory": self.mem_ok}[metric]
        return [table[(c, cond)] for c in self.cases]

    def case_confidence(self, case: str, cond: str) -> float | None:
        vals = [r["conf"] for r in self.by_cell[(case, cond)] if r["is_vuln"] and r["conf"] is not None]
        return sum(vals) / len(vals) if vals else None


def pairwise(study: Study, metric: str) -> dict:
    """Exact McNemar for all three pairings of a metric, Holm-adjusted as one family."""
    tests, raw = {}, {}
    for first, second in (("device", "both"), ("host", "both"), ("device", "host")):
        label = f"{first}-vs-{second}"
        res = mcnemar_exact(study.vector(metric, first), study.vector(metric, second))
        tests[label] = res
        raw[label] = res["p"]
    for label, adj in holm(raw).items():
        tests[label]["p_holm"] = adj
    return tests


def confidence_tests(study: Study, unit: str) -> dict:
    """Wilcoxon on paired confidence, restricted to cases both conditions found."""
    out, raw = {}, {}
    for first, second in (("device", "both"), ("host", "both"), ("device", "host")):
        label = f"{first}-vs-{second}"
        diffs = []
        if unit == "run":
            for case in study.cases:
                for rep in ("1", "2", "3"):
                    a = next((r for r in study.by_cell[(case, first)] if r["rep"] == rep), None)
                    b = next((r for r in study.by_cell[(case, second)] if r["rep"] == rep), None)
                    if a and b and a["is_vuln"] and b["is_vuln"]:
                        diffs.append(b["conf"] - a["conf"])
        else:
            for case in study.cases:
                if study.detected[(case, first)] and study.detected[(case, second)]:
                    ca, cb = study.case_confidence(case, first), study.case_confidence(case, second)
                    if ca is not None and cb is not None:
                        diffs.append(cb - ca)
        res = wilcoxon_signed_rank(diffs)
        res["n_pairs"] = len(diffs)
        res["mean_delta"] = sum(diffs) / len(diffs) if diffs else 0.0
        out[label] = res
        raw[label] = res["p"]
    for label, adj in holm(raw).items():
        out[label]["p_holm"] = adj
    return out


def quality_table(study: Study, unit: str = "run") -> dict:
    table = {}
    for cond in CONDITIONS:
        runs, found = study.all_runs(cond), study.findings(cond)

        if unit == "run":
            n = len(found)
            type_ok = sum(r["type_ok"] for r in found)
            mem_ok = sum(r["mem_ok"] for r in found)
            cites_host = sum(r["cites_host"] for r in found)
            cites_device = sum(r["cites_device"] for r in found)
            cites_both = sum(r["cites_both"] for r in found)
            confs = [r["conf"] for r in found if r["conf"] is not None]
            mean_conf = sum(confs) / len(confs) if confs else 0.0
        else:
            detected = [c for c in study.cases if study.detected[(c, cond)]]
            n = len(detected)
            type_ok = sum(study.type_ok[(c, cond)] for c in detected)
            mem_ok = sum(study.mem_ok[(c, cond)] for c in detected)
            cites_host = sum(study.cell_majority(c, cond, "cites_host") for c in detected)
            cites_device = sum(study.cell_majority(c, cond, "cites_device") for c in detected)
            cites_both = sum(study.cell_majority(c, cond, "cites_both") for c in detected)
            # Mean of per-case means: one testcase, one vote.
            per_case = [study.case_confidence(c, cond) for c in detected]
            mean_conf = sum(per_case) / len(per_case) if per_case else 0.0

        d = n or 1
        table[cond] = {
            "unit": unit,
            "n_runs": len(runs),
            "correct_verdict": sum(r["is_vuln"] for r in runs),
            "denominator": n,
            "n_findings": len(found),
            "type_correct": type_ok,
            "type_correct_pct": 100.0 * type_ok / d,
            "memory_correct": mem_ok,
            "memory_correct_pct": 100.0 * mem_ok / d,
            "cites_host_pct": 100.0 * cites_host / d,
            "cites_device_pct": 100.0 * cites_device / d,
            "cites_both_pct": 100.0 * cites_both / d,
            "mean_confidence": mean_conf,
        }
    return table


def family_table(study: Study) -> dict:
    fam: dict[str, dict] = {}
    for case in study.cases:
        cat = study.manifest[case]["category"]
        row = fam.setdefault(cat, {"n": 0, **{k: 0 for k in CONDITIONS}})
        row["n"] += 1
        for cond in CONDITIONS:
            row[cond] += study.detected[(case, cond)]
    fam["TOTAL"] = {"n": len(study.cases),
                    **{k: sum(study.detected[(c, k)] for c in study.cases) for k in CONDITIONS}}
    return fam


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def report(study: Study, results: dict, out=sys.stdout) -> None:
    w = lambda s="": print(s, file=out)
    q = results["cochran_q"]

    w("=" * 78)
    w("Host-device case study: grading and statistics")
    w("=" * 78)
    w(f"runs: {len(study.runs)}   testcases: {len(study.cases)}   "
      f"conditions: {len(CONDITIONS)}   majority rule: >={study.majority}/3")
    unanimous = sum(1 for c in study.cases for k in CONDITIONS
                    if sum(r["is_vuln"] for r in study.by_cell[(c, k)]) in (0, 3))
    w(f"cells: {len(study.cases) * len(CONDITIONS)}   unanimous across reps: {unanimous}")
    w()

    w("-- Table 1: detections per family " + "-" * 44)
    w(f"{'family':<14}{'n':>4}" + "".join(f"{COND_LABEL[k]:>13}" for k in CONDITIONS))
    fam = results["family_table"]
    for cat in sorted(k for k in fam if k != "TOTAL"):
        row = fam[cat]
        w(f"{cat:<14}{row['n']:>4}" + "".join(f"{row[k]:>13}" for k in CONDITIONS))
    row = fam["TOTAL"]
    w(f"{'TOTAL':<14}{row['n']:>4}" + "".join(f"{row[k]:>13}" for k in CONDITIONS))
    w()

    unit = results["table_unit"]
    w(f"-- Table 2: report quality (unit: {unit}) " + "-" * 36)
    qt = results["quality_table"]
    w("   denominator: " + ", ".join(
        f"{COND_LABEL[k]} {qt[k]['denominator']}"
        + (" findings" if unit == "run" else " testcases detected") for k in CONDITIONS))
    rows = [
        ("Correct verdict (of 99 runs)", lambda d: f"{d['correct_verdict']}"),
        ("Defect type correct", lambda d: f"{d['type_correct_pct']:.0f}% ({d['type_correct']}/{d['denominator']})"),
        ("Memory space correct", lambda d: f"{d['memory_correct_pct']:.0f}% ({d['memory_correct']}/{d['denominator']})"),
        ("Cites host evidence", lambda d: f"{d['cites_host_pct']:.0f}%"),
        ("Cites device evidence", lambda d: f"{d['cites_device_pct']:.0f}%"),
        ("Cites evidence from both", lambda d: f"{d['cites_both_pct']:.0f}%"),
        ("Mean confidence", lambda d: f"{d['mean_confidence']:.2f}"),
    ]
    w(f"{'metric':<30}" + "".join(f"{COND_LABEL[k]:>18}" for k in CONDITIONS))
    for label, fn in rows:
        w(f"{label:<30}" + "".join(f"{fn(qt[k]):>18}" for k in CONDITIONS))
    if unit == "run":
        w("(percentages are conditional on the agent having produced a finding at all;")
        w(" the unit is the run, unlike every other table -- see --table-unit case)")
    else:
        w("(percentages are conditional on the condition having detected the case; the")
        w(" denominators are Table 1's totals, so the two tables share one unit)")
    w()

    w("-- Cochran's Q (detection, 33 paired cases) " + "-" * 34)
    w(f"  column totals G = {dict(zip(CONDITIONS, q['col_totals']))}   T = {q['T']}")
    w(f"  sum G^2 = {q['sum_col_sq']}   sum L^2 = {q['sum_row_sq']}")
    w(f"  Q = {len(CONDITIONS) - 1} * ({len(CONDITIONS)}*{q['sum_col_sq']} - {q['T']}^2)"
      f" / ({len(CONDITIONS)}*{q['T']} - {q['sum_row_sq']})"
      f" = {q['numerator']}/{q['denominator']} = {q['Q']:.4f}")
    w(f"  df = {q['df']}   p = {fmt_p(q['p'])}")
    w()

    for metric, title in (("detection", "detection"),
                          ("type", "end-to-end defect type (a miss counts as a failure)"),
                          ("memory", "end-to-end memory space (a miss counts as a failure)")):
        w(f"-- McNemar (exact, two-sided) + Holm: {title} " + "-" * max(3, 74 - len(title)))
        totals = {k: sum(study.vector(metric, k)) for k in CONDITIONS}
        w(f"  per-condition totals (of {len(study.cases)}): {totals}")
        if metric == "memory" and all(study.vector("memory", k) == study.vector("type", k)
                                      for k in CONDITIONS):
            w("  note: identical to the defect-type vectors -- the per-run rates differ,")
            w("        but the >=2/3 rule lands on the same cases for both metrics.")
        for label, t in results["pairwise"][metric].items():
            first, second = label.split("-vs-")
            w(f"  {label:<20} b={t['b10']:>2} (only {first}), c={t['b01']:>2} (only {second}),"
              f" n={t['n_discordant']:>2}   p={fmt_p(t['p'])}   p_holm={fmt_p(t['p_holm'])}")
        w()

    w(f"-- Wilcoxon signed-rank: confidence (pairing unit: {results['confidence_unit']}) "
      + "-" * 30)
    w("   restricted to cases both conditions in the comparison detected")
    for label, t in results["confidence"].items():
        w(f"  {label:<20} pairs={t['n_pairs']:>3} nonzero={t['n']:>3} W={t['W']:>7}"
          f"  mean delta={t['mean_delta']:+.3f}   p={fmt_p(t['p'])}"
          f"   p_holm={fmt_p(t['p_holm'])}   [{t['method']}]")
    w()

    nine = results["all_three"]
    w(f"-- Cases detected by all three conditions (n={nine['n']}) " + "-" * 32)
    w(f"   {', '.join(nine['cases'])}")
    for cond in CONDITIONS:
        d = nine["per_condition"][cond]
        w(f"   {COND_LABEL[cond]:<12} findings={d['findings']:>3}"
          f"  cites both={d['cites_both']:>3}"
          f"  mean confidence={d['mean_confidence']:.3f}")
    w()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=CASE_STUDY / "results" / "runs.csv",
                   help="the driver's runs.csv")
    p.add_argument("--manifest", type=Path, default=CASE_STUDY / "manifest.csv",
                   help="ground truth")
    p.add_argument("--majority", type=int, default=2,
                   help="repetitions that must agree for a cell to count as detected")
    p.add_argument("--confidence-unit", choices=("run", "case"), default="case",
                   help="pairing unit for the confidence tests")
    p.add_argument("--table-unit", choices=("run", "case"), default="run",
                   help="unit for the report-quality table: 'run' scores every "
                        "finding, 'case' scores the majority vote per testcase and "
                        "so shares Table 1's unit and denominators")
    p.add_argument("--json", type=Path, default=None, help="write results as JSON")
    args = p.parse_args()

    for path in (args.runs, args.manifest):
        if not path.is_file():
            print(f"error: {path} not found", file=sys.stderr)
            return 2

    study = Study(args.runs, args.manifest, args.majority)

    matrix = [[study.detected[(c, k)] for k in CONDITIONS] for c in study.cases]
    all_three = [c for c in study.cases if all(study.detected[(c, k)] for k in CONDITIONS)]
    results = {
        "n_runs": len(study.runs),
        "conditions": list(CONDITIONS),
        "majority": study.majority,
        "family_table": family_table(study),
        "table_unit": args.table_unit,
        "quality_table": quality_table(study, args.table_unit),
        "cochran_q": cochran_q(matrix),
        "pairwise": {m: pairwise(study, m) for m in ("detection", "type", "memory")},
        "confidence_unit": args.confidence_unit,
        "confidence": confidence_tests(study, args.confidence_unit),
        "all_three": {
            "n": len(all_three),
            "cases": all_three,
            "per_condition": {
                k: {
                    "findings": sum(1 for c in all_three for r in study.by_cell[(c, k)] if r["is_vuln"]),
                    "cites_both": sum(1 for c in all_three for r in study.by_cell[(c, k)]
                                      if r["is_vuln"] and r["cites_both"]),
                    "mean_confidence": (
                        sum(study.case_confidence(c, k) for c in all_three) / len(all_three)
                        if all_three else 0.0),
                } for k in CONDITIONS
            },
        },
        "grading_rules": {
            "type": [{"name": n, "pattern": pat} for n, pat in TYPE_RULES],
            "memory_space": [{"name": n, "pattern": pat} for n, pat in MEMSPACE_RULES],
            "heap_accepts": list(HEAP_ACCEPTS),
            "unmatched": "graded ambiguous, which counts as a miss",
        },
    }

    report(study, results)

    if args.json:
        args.json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
