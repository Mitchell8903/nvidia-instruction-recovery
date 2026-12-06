#!/usr/bin/env bash
# End-to-end test for the host<->device cross-reference (CudaHostAnalyzer).
#
# For each CUDA host binary given, this:
#   1. imports it through CubinLoader, producing one program per device cubin
#   2. imports it again through ElfLoader as the host program, with analysis --
#      which is what runs CudaHostAnalyzer
#   3. runs ReportCudaLinks over the host program and every device program, and
#      checks the mapping was recovered in BOTH directions:
#        host   >= 1 CUDA bookmark and >= 1 external reference into a device program
#        device >= 1 CUDA bookmark naming the host stub
#
# A binary with no device code (nothing registers a kernel) is expected to
# produce no links and is reported as "nokernel", not a failure -- see the
# has_device_code column of case_study/manifest.csv.
#
# Requires GHIDRA_INSTALL_DIR (Ghidra 12.x) and an installed/compiled extension;
# it compiles and installs the module itself, like tools/smoke_test.sh. No CUDA
# toolkit is needed -- the binaries are inputs, not something we build here.
#
#   bash tools/link_test.sh                          # every case_study testcase
#   bash tools/link_test.sh path/to/a.out ...        # specific binaries
# NOTE: this installs the extension into a FIXED path under ~/.config/ghidra,
# so two runs of this (or of the sibling test script) must not overlap -- a
# concurrent reinstall swaps the extension out from under a running import and
# produces spurious failures.
set -uo pipefail

: "${GHIDRA_INSTALL_DIR:?set GHIDRA_INSTALL_DIR to a Ghidra install}"
GH="$GHIDRA_INSTALL_DIR"
HERE="$(cd "$(dirname "$0")/.." && pwd)"           # NVGhidra/
REPO="$(cd "$HERE/.." && pwd)"                      # project root
VER="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' "$GH/Ghidra/application.properties" | head -1)"
UEXT="$HOME/.config/ghidra/ghidra_${VER}_PUBLIC/Extensions/NVGhidra"
AIRCOMP="$(ls "$HERE"/lib/aircompressor-*.jar | head -1)"
CP="$(find "$GH/Ghidra" -name '*.jar' | tr '\n' ':')$AIRCOMP"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Default subject: every built case_study testcase.
if [ "$#" -gt 0 ]; then
    BINARIES=("$@")
else
    mapfile -t BINARIES < <(
        for d in "$REPO"/case_study/testcases/*/; do
            n="$(basename "$d")"
            [ -x "$d$n" ] && echo "$d$n"
        done)
fi
if [ "${#BINARIES[@]}" -eq 0 ]; then
    echo "no binaries to test (build them with case_study/build.sh)" >&2
    exit 1
fi

echo "== compile + install extension to $UEXT =="
# data/languages must already hold compiled .sla files (tools/build.sh step 2);
# the cross-reference test does not depend on which architectures those are.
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

pass=0; nokernel=0; fail=0
for bin in "${BINARIES[@]}"; do
    name="$(basename "$bin")"
    proj="$WORK/proj_$name"
    log="$WORK/$name.log"
    mkdir -p "$proj"

    # 1. device side: every cubin the container carries, as its own program.
    bash "$GH/support/analyzeHeadless" "$proj" link -import "$bin" \
        -loader CubinLoader -noanalysis >"$log" 2>&1
    # 2. host side, analyzed -- this is what runs CudaHostAnalyzer.
    bash "$GH/support/analyzeHeadless" "$proj" link -import "$bin" \
        -loader ElfLoader -scriptPath "$HERE/ghidra_scripts" \
        -postScript ReportCudaLinks.java >>"$log" 2>&1
    # 3. device side again, to read back what the analyzer wrote into it. Only the
    #    cubins -- the loader names them "<base>.sm<NNN>.<i>.cubin" -- so the host
    #    program's own links are not counted a second time.
    bash "$GH/support/analyzeHeadless" "$proj" link -process '*.cubin' -recursive -noanalysis \
        -scriptPath "$HERE/ghidra_scripts" -postScript ReportCudaLinks.java >>"$log" 2>&1

    host_links=$(grep -c "CUDALINK.*launch stub for" "$log")
    # CUDAXREF counts only references the analyzer created (marked by a CUDA bookmark),
    # not every external reference in the program.
    host_xrefs=$(grep -c "CUDAXREF" "$log")
    dev_links=$(grep -c "CUDALINK.*launched from host" "$log")
    # Why a binary produced nothing: not a CUDA host at all vs. analyzed and empty.
    notes=$(grep -c "CUDANOTE.*not a CUDA host program" "$log")

    if [ "$host_links" -eq 0 ] && [ "$dev_links" -eq 0 ] && [ "$notes" -gt 0 ]; then
        echo "NOTHOST  $name  (no __cudaRegisterFunction symbol; analyzer does not apply)"
        nokernel=$((nokernel+1))
    elif [ "$host_links" -eq 0 ] && [ "$dev_links" -eq 0 ]; then
        echo "NOKERNEL $name  (no kernel registered; nothing to cross-reference)"
        nokernel=$((nokernel+1))
    elif [ "$host_links" -gt 0 ] && [ "$host_xrefs" -gt 0 ] && [ "$dev_links" -gt 0 ]; then
        kernel=$(grep -m1 "CUDALINK.*launch stub for" "$log" | sed 's/.*launch stub for //;s/\t.*//')
        echo "OK       $name  host=$host_links xref=$host_xrefs device=$dev_links  ($kernel)"
        pass=$((pass+1))
    else
        echo "FAIL     $name  host=$host_links xref=$host_xrefs device=$dev_links" >&2
        grep -E "CUDALINK|CUDAXREF|CUDASUMMARY|CUDANOTE" "$log" | head -5 >&2
        cp "$log" "/tmp/link_test_$name.log"
        echo "         full log: /tmp/link_test_$name.log" >&2
        fail=$((fail+1))
    fi
    rm -rf "$proj"
done

echo "---"
echo "linked: $pass   no kernel: $nokernel   failed: $fail   (of ${#BINARIES[@]})"
[ "$fail" -eq 0 ]
