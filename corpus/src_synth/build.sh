#!/usr/bin/env bash
# Compile the synthetic kernel corpus in this directory into ONE shared lib,
# corpus/bin_recover/synth_kernels.so — one fatbin per kernel, each holding that
# kernel's SASS for every architecture. That is all `extract` reads; the library is
# never loaded or run, and no GPU is needed to build or extract it.
#
# ONE .so, NOT ~20k. There is one kernel per kernel_*.cu here, so a per-file .so would
# put tens of thousands of files in bin_recover/. They are linked together instead;
# `extract` then reads one file and finds every fatbin inside it. The hand-written
# ../src_targeted/ kernels build the same way, into their own single .so.
#
# THE SOURCES ARE NOT EDITED. They are generated data, not code we maintain, so the
# build has to take them exactly as they are. Two things make that work:
#
#  * Every file declares the same entry point, `extern "C" __global__ void
#    kernel_entry(...)`. extern "C" means no mangling, so 20k objects would collide on
#    one symbol. The rename happens in the compiler instead — `-Dkernel_entry=<file
#    stem>`, in compile_one — which is why each kernel shows up in the SASS as
#    `kernel_000123` rather than as 20k copies of one name.
#  * Helper symbols still collide (two generated files independently defining, say,
#    `dotProduct`), which is why the link allows multiple definitions; see
#    ../buildlib.sh for why that is harmless when only fatbins are read.
#
# EVERY KERNEL HERE COMPILES. The generator produced 33,282 sources; the 13,513 that
# nvcc rejected (undeclared identifiers, type errors, missing includes) were removed,
# leaving exactly the 19,769 kernels in the synth_kernels.so used for recovery. A
# rejection (e.g. under a different nvcc) is still skipped, not fatal: the first error
# line for each lands in $OBJ/failed.txt.
#
# Knobs (all optional):
#   ARCHS="sm_80 sm_120"  architectures (default: torch's own set; see ../gencode.sh)
#   JOBS=8                parallel nvcc processes (default: nproc)
#   LIMIT=200             build only the first N kernels — use this to smoke-test
#   LIBNAME=synth_kernels output stem, -> $BIN/<LIBNAME>.so
#   OBJDIR=/path          where objects live (default ./.objs; expect ~100 KB each)
#
# Objects are kept and reused when newer than their source, so a re-run after adding
# kernels only compiles the new ones. Delete $OBJ to force a full rebuild.
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
. "$SRC/../gencode.sh"          # -> BIN, KEPT, GENCODE
. "$SRC/../buildlib.sh"         # -> compile_one, link_objects

JOBS="${JOBS:-$(nproc)}"
LIMIT="${LIMIT:-0}"
OBJ="${OBJDIR:-$SRC/.objs}"
OUT="$BIN/${LIBNAME:-synth_kernels}.so"
mkdir -p "$OBJ"
NVCC_FLAGS="$GENCODE -c -Xcompiler -fPIC -std=c++17"
export -f compile_one
export OBJ NVCC_FLAGS

# Progress: nvcc is silent and this runs for a long while, so tick off the object
# count in the background rather than leaving the terminal dead for an hour.
ticker() {
    while sleep 30; do
        printf '  ... %s objects\n' "$(find "$OBJ" -maxdepth 1 -name '*.o' | wc -l)"
    done
}

echo "architectures:$KEPT"
echo "sources:      $SRC"
echo "objects:      $OBJ"
echo "output:       $OUT"

# awk rather than head: with pipefail, head closing the pipe early would fail the sort.
LIST="$OBJ/sources.txt"
find "$SRC" -maxdepth 1 -name 'kernel_*.cu' | sort |
    awk -v n="$LIMIT" 'n > 0 && NR > n { next } { print }' > "$LIST"
TOTAL="$(wc -l < "$LIST")"
echo "compiling $TOTAL kernels with $JOBS jobs (failures are skipped, not fatal)"

ticker & TICKER=$!
trap 'kill "$TICKER" 2>/dev/null || true' EXIT
# `|| true`: a rejected source is expected here, so it must not fail the whole build.
# compile_one still prints its one-line reason, which is what lands in failed.txt.
xargs -a "$LIST" -P "$JOBS" -I{} bash -c 'compile_one "$@" || true' _ {} > "$OBJ/failed.txt"
kill "$TICKER" 2>/dev/null || true; trap - EXIT

echo "$(wc -l < "$OBJ/failed.txt") sources rejected (see $OBJ/failed.txt)"
link_objects "$OUT"
