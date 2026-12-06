#!/usr/bin/env bash
# End-to-end test for kernel parameter recovery (CudaKernelParamAnalyzer) and the
# host-side type join (CudaHostAnalyzer).
#
# For each CUDA binary given it imports the cubins, then the host program, then
# reads back what the analyzers wrote and checks:
#   1. every kernel with parameters got a parameter table at its entry
#   2. every parameter got a labelled constant-bank slot
#   3. c[0x0][...] reads inside the parameter window got cross-references
#      (per binary this may legitimately be zero -- see total_uses below)
#   4. C++-mangled kernels got DECLARED TYPES joined in from the host signature
#      (extern "C" kernels are expected to stay typeless and are not failed for it)
#
# The layout decode itself is checked separately, against cuobjdump, by
# tools/param_oracle.py -- that is the test of the format hypothesis; this is the
# test that Ghidra ends up showing it.
#
# Requires GHIDRA_INSTALL_DIR (Ghidra 12.x). The CUDA toolkit is only needed to
# build the probe; with prebuilt binaries passed as arguments it is not.
#
#   bash tools/param_test.sh                     # probe (needs nvcc) + case_study
#   bash tools/param_test.sh path/to/a.out ...   # specific binaries
# NOTE: this installs the extension into a FIXED path under ~/.config/ghidra,
# so two runs of this (or of the sibling test script) must not overlap -- a
# concurrent reinstall swaps the extension out from under a running import and
# produces spurious failures.
set -uo pipefail

: "${GHIDRA_INSTALL_DIR:?set GHIDRA_INSTALL_DIR to a Ghidra install}"
GH="$GHIDRA_INSTALL_DIR"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
VER="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' "$GH/Ghidra/application.properties" | head -1)"
UEXT="$HOME/.config/ghidra/ghidra_${VER}_PUBLIC/Extensions/NVGhidra"
AIRCOMP="$(ls "$HERE"/lib/aircompressor-*.jar | head -1)"
CP="$(find "$GH/Ghidra" -name '*.jar' | tr '\n' ':')$AIRCOMP"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

BINARIES=("$@")
if [ "${#BINARIES[@]}" -eq 0 ]; then
    if command -v nvcc >/dev/null; then
        nvcc -arch=sm_120 -o "$WORK/param_probe" "$HERE/tools/param_probe.cu" 2>/dev/null \
            && BINARIES+=("$WORK/param_probe")
    fi
    for d in "$REPO"/case_study/testcases/*/; do
        n="$(basename "$d")"
        [ -x "$d$n" ] && BINARIES+=("$d$n")
    done
fi
if [ "${#BINARIES[@]}" -eq 0 ]; then
    echo "no binaries to test (build case_study, or install the CUDA toolkit)" >&2
    exit 1
fi

echo "== compile + install extension =="
if ! ls "$HERE"/data/languages/*.sla >/dev/null 2>&1; then
    echo "no compiled .sla in data/languages -- run tools/build.sh first" >&2
    exit 1
fi
mkdir -p "$WORK/cls"
javac -proc:none -classpath "$CP" -d "$WORK/cls" "$HERE"/src/main/java/nvidiasass/*.java || exit 1
rm -rf "$UEXT"
mkdir -p "$UEXT/lib" "$UEXT/data"
( cd "$WORK/cls" && jar cf "$UEXT/lib/NVGhidra.jar" nvidiasass )
cp "$AIRCOMP" "$UEXT/lib/"
cp -r "$HERE/data/languages" "$UEXT/data/languages"
cp "$HERE/data/ExtensionPoint.manifest" "$UEXT/data/"
: > "$UEXT/Module.manifest"
printf 'name=NVGhidra\nversion=%s\n' "$VER" > "$UEXT/extension.properties"

pass=0; noparams=0; fail=0; total_uses=0
for bin in "${BINARIES[@]}"; do
    name="$(basename "$bin")"
    proj="$WORK/proj_$name"; log="$WORK/$name.log"
    mkdir -p "$proj"

    # 1. device side WITH analysis, so CudaKernelParamAnalyzer runs standalone --
    #    this is the device-only condition, and it must already resolve the slots.
    bash "$GH/support/analyzeHeadless" "$proj" p -import "$bin" \
        -loader CubinLoader >"$log" 2>&1
    bash "$GH/support/analyzeHeadless" "$proj" p -process '*.cubin' -recursive -noanalysis \
        -scriptPath "$HERE/ghidra_scripts" -postScript ReportCudaParams.java >"$WORK/$name.dev" 2>&1
    dev_tables=$(grep -c "PARAMTABLE" "$WORK/$name.dev")
    dev_slots=$(grep -c "PARAMSLOT" "$WORK/$name.dev")

    # 2. host side, which re-applies the annotation with the declared types.
    bash "$GH/support/analyzeHeadless" "$proj" p -import "$bin" \
        -loader ElfLoader >>"$log" 2>&1
    bash "$GH/support/analyzeHeadless" "$proj" p -process '*.cubin' -recursive -noanalysis \
        -scriptPath "$HERE/ghidra_scripts" -postScript ReportCudaParams.java >>"$log" 2>&1

    tables=$(grep -c "PARAMTABLE" "$log")
    slots=$(grep -c "PARAMSLOT" "$log")
    uses=$(grep -c "PARAMUSE" "$log")
    # A mangled (_Z...) kernel must carry types; extern "C" legitimately does not.
    mangled=$(grep "PARAMTABLE _Z" "$log" | wc -l)
    typed=$(grep "PARAMTABLE _Z" "$log" | grep -cE "param_[0-9]+ +[0-9]+ bytes? +[A-Za-z]")

    total_uses=$((total_uses+uses))
    # uses==0 is legitimate: a declared parameter the kernel never reads is dead
    # code to ptxas, which emits no load for it (case_study local3 takes an int it
    # never touches). So this is not a per-binary pass condition -- the suite
    # asserts the total instead, which still catches a wholesale regression.
    if [ "$tables" -eq 0 ] && [ "$dev_tables" -eq 0 ]; then
        echo "NOPARAMS $name  (no kernel takes parameters)"
        noparams=$((noparams+1))
    elif [ "$slots" -gt 0 ] && [ "$typed" -eq "$mangled" ] \
         && [ "$dev_tables" -eq "$tables" ] && [ "$dev_slots" -eq "$slots" ]; then
        echo "OK       $name  kernels=$tables slots=$slots uses=$uses" \
             "typed=$typed/$mangled device-only=$dev_tables/$dev_slots"
        pass=$((pass+1))
    else
        echo "FAIL     $name  kernels=$tables slots=$slots uses=$uses typed=$typed/$mangled" \
             "device-only=$dev_tables/$dev_slots (expected $tables/$slots)" >&2
        grep -E "PARAMTABLE|PARAMSUMMARY" "$log" | head -5 >&2
        cp "$log" "/tmp/param_test_$name.log"
        echo "         full log: /tmp/param_test_$name.log" >&2
        fail=$((fail+1))
    fi
    rm -rf "$proj"
done

echo "---"
echo "with parameters: $pass   no parameters: $noparams   failed: $fail   (of ${#BINARIES[@]})"
echo "parameter reads cross-referenced: $total_uses"
if [ "$total_uses" -eq 0 ] && [ "$pass" -gt 0 ]; then
    echo "FAIL: no parameter read was cross-referenced anywhere -- annotation regressed" >&2
    fail=$((fail+1))
fi
[ "$fail" -eq 0 ]
