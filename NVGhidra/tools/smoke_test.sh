#!/usr/bin/env bash
# End-to-end smoke test for the NVGhidra extension.
#
#   1. generate a SLEIGH variant per requested arch from tables/<sm>, into a
#      scratch language dir (its .ldefs names exactly those archs)
#   2. compile each variant and the CubinLoader against $GHIDRA_INSTALL_DIR
#   3. install the extension into the user extensions dir
#   4. for each arch: synthesize a cubin of that arch from a committed corpus JSON
#   5. import it through CubinLoader, sweep-disassemble, and report the
#      mnemonic-level match rate against nvdisasm's text
#
# With more than one arch this is also the multi-variant test: the import is run
# WITHOUT naming a language, so the loader has to pick the right variant out of
# the several installed, and step 5 fails if it picked another one.
#
# Requires GHIDRA_INSTALL_DIR (Ghidra 12.x). No CUDA toolkit needed: the SASS
# bytes and expected text come from the checked-in corpus.
#
#   bash tools/smoke_test.sh                      # sm_120 (default)
#   SM=sm_90 bash tools/smoke_test.sh             # another arch
#   SM="sm_75 sm_120" bash tools/smoke_test.sh    # two variants side by side
#   SM=sm_90 bash tools/smoke_test.sh <corpus>    # explicit corpus (single arch)
set -euo pipefail

: "${GHIDRA_INSTALL_DIR:?set GHIDRA_INSTALL_DIR to a Ghidra install}"
GH="$GHIDRA_INSTALL_DIR"
SM="${SM:-sm_120}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # NVGhidra/
REPO="$(cd "$HERE/.." && pwd)"                     # project root
LANGDIR="$HERE/data/languages"
CORPUS="${1:-}"                                    # else per-arch default below

VER="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' "$GH/Ghidra/application.properties" | head -1)"
UEXT="$HOME/.config/ghidra/ghidra_${VER}_PUBLIC/Extensions/NVGhidra"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
AIRCOMP="$(ls "$HERE"/lib/aircompressor-*.jar | head -1)"
CP="$(find "$GH/Ghidra" -name '*.jar' | tr '\n' ':')$AIRCOMP"
FAILED=0

echo "== 1. generate SLEIGH variant(s) from tables/ (SM=$SM) =="
# Into a scratch dir, so the .ldefs lists exactly these archs (Ghidra rejects the
# whole file if a listed variant has no .sla) and data/languages is left alone.
mkdir -p "$WORK/languages"
( cd "$REPO" && python3 -m scripts.cli sleigh --sm $SM --out-dir "$WORK/languages" )
cp "$LANGDIR"/nvidia_sass.pspec "$LANGDIR"/nvidia_sass.cspec "$WORK/languages/"

echo "== 2. compile SLEIGH and loader =="
for spec in "$WORK"/languages/sm_*.slaspec; do
    echo "   $(basename "$spec")"
    bash "$GH/support/sleigh" "$spec" >/dev/null
done
mkdir -p "$WORK/cls"
javac -proc:none -classpath "$CP" -d "$WORK/cls" "$HERE"/src/main/java/nvidiasass/*.java

echo "== 3. install extension to $UEXT =="
rm -rf "$UEXT"
mkdir -p "$UEXT/lib" "$UEXT/data"
( cd "$WORK/cls" && jar cf "$UEXT/lib/NVGhidra.jar" nvidiasass )
cp "$AIRCOMP" "$UEXT/lib/"                               # zstd decoder for compressed fatbins
cp -r "$WORK/languages" "$UEXT/data/languages"
cp "$HERE"/data/ExtensionPoint.manifest "$UEXT/data/"   # lets ClassSearcher scan the loader jar
: > "$UEXT/Module.manifest"
printf 'name=NVGhidra\nversion=%s\n' "$VER" > "$UEXT/extension.properties"

for sm in $SM; do
    corpus="${CORPUS:-$(ls "$REPO"/corpus/$sm/*.json | grep -v '\.test\.json$' | head -1)}"
    echo
    echo "== 4. [$sm] synthesize cubin from $(basename "$corpus") =="
    python3 "$HERE/tools/make_test_cubin.py" --sm "$sm" \
        "$corpus" "$WORK/$sm.cubin" "$WORK/$sm.expected.txt" 500

    echo "== 5. [$sm] import via CubinLoader and disassemble =="
    # No -processor/-cspec: the loader must pick the variant itself, from the
    # cubin's e_flags. The language it chose is echoed by SweepDisassemble and
    # checked below -- that is the multi-variant assertion.
    export GHIDRA_DIS_OUT="$WORK/$sm.ghidra.txt"
    mkdir -p "$WORK/proj"
    bash "$GH/support/analyzeHeadless" "$WORK/proj" "smoke_$sm" \
        -import "$WORK/$sm.cubin" -loader CubinLoader -noanalysis \
        -scriptPath "$HERE/ghidra_scripts" -postScript SweepDisassemble.java \
        -deleteProject > "$WORK/$sm.headless.log" 2>&1 || true
    grep -E "SWEEP|Using Loader|ERROR " "$WORK/$sm.headless.log" || true

    echo "== [$sm] result =="
    # Coverage and the mnemonic rate are reported; a displacement mismatch FAILS
    # (the python below exits nonzero), because it means an address is printed
    # wrong rather than incompletely.
    if ! python3 - "$WORK/$sm.ghidra.txt" "$WORK/$sm.expected.txt" "$sm" <<'PY'
import re, sys
def mnem(text):
    text = re.sub(r"@!?U?P\w+\s+", "", text.strip())   # drop guard predicate
    return text.split()[0] if text.split() else ""
# A memory operand's byte displacement, e.g. "[R8.64+0xb]" -> "+0xb". The address
# it names is wrong, not merely less detailed, if Ghidra prints a different set of
# these than nvdisasm did -- a dropped displacement makes an out-of-bounds access
# read as in-bounds -- so they are checked separately from the mnemonic.
DISP = re.compile(r"\[[^\[\]]*?(\+-?0x[0-9a-f]+)\]")
# Ghidra sweep output: "<offset_hex>\t<text>" for each DECODED slot.
got = {}
for line in open(sys.argv[1]):
    if "\t" not in line:
        continue
    off, text = line.rstrip("\n").split("\t", 1)
    if mnem(text) == "UNK":   # catch-all for unrecovered forms; not real coverage
        continue
    got[int(off, 16)] = text.strip()
# expected[i] is the instruction at byte offset 16*i.
exp = [l.strip() for l in open(sys.argv[2]) if l.strip()]
total = len(exp)
decoded = sum(1 for i in range(total) if 16 * i in got)
match = sum(1 for i in range(total) if 16 * i in got and mnem(got[16 * i]) == mnem(exp[i]))
disp_total = disp_ok = 0
bad = []
for i in range(total):
    want = DISP.findall(exp[i])
    if not want or 16 * i not in got:
        continue
    disp_total += 1
    if DISP.findall(got[16 * i]) == want:
        disp_ok += 1
    elif len(bad) < 3:
        bad.append(f"      want {exp[i]}\n      got  {got[16 * i]}")
print(f"{sys.argv[3]}: decoded {decoded}/{total} instructions "
      f"({100*decoded/max(total,1):.1f}% coverage); "
      f"mnemonic match {match}/{decoded} "
      f"= {100*match/max(decoded,1):.1f}% of decoded")
print(f"{sys.argv[3]}: memory displacement match {disp_ok}/{disp_total} "
      f"of decoded instructions that carry one")
for b in bad:
    print(b)
sys.exit(1 if disp_ok != disp_total else 0)
PY
    then
        echo "$sm: FAIL - memory displacements disagree with nvdisasm" >&2
        FAILED=1
    fi
    # The loader must have chosen THIS arch's variant, not another installed one.
    if grep -q "language=NVIDIA_SASS:LE:128:$sm " "$WORK/$sm.headless.log"; then
        echo "$sm: language NVIDIA_SASS:LE:128:$sm selected by the loader  OK"
    else
        echo "$sm: FAIL - loader did not select NVIDIA_SASS:LE:128:$sm" >&2
        grep -E "language=" "$WORK/$sm.headless.log" >&2 || true
        FAILED=1
    fi
done

exit "$FAILED"
