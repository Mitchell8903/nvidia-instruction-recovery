#!/usr/bin/env bash
# Compile the targeted coverage kernels in this directory into ONE shared lib,
# corpus/bin_recover/target_kernels.so. Each .cu contributes its own fatbin, whose
# SASS the corpus extractor reads (no GPU needed to build or extract). These kernels
# exercise instruction families the ML-heavy binaries under-sample — so every
# architecture's corpus gets them.
#
# ONE TARGET PER GAP FAMILY. Each target_<family>.cu is named for the instruction
# family it exists to cover, and its header says which measured gap motivated it. Do
# not add a catch-all: a grab-bag target makes it impossible to tell which source is
# covering which gap, or to drop one when its family is covered from elsewhere. That
# attribution now lives in the *kernel names* inside the .so (every function is still
# named for its family, e.g. ftz_cbank, wide_mul) rather than in a per-family filename
# in bin_recover/ — one library per source tree, matching ../src_synth/.
#
#   atomic      global/generic atomics (ATOM/RED)
#   double      FP64 arithmetic (DADD/DMUL/DFMA)
#   float       FP32 arithmetic, precise (FADD/FMUL/FFMA)
#   ftz         flush-to-zero FP32 across reg/imm/cbank operands (*.FTZ)
#   funnelshift funnel shifts, incl. the .W wrap variants (SHF.*.W.*)
#   half        scalar FP16
#   int         integer ALU (IADD3/IMAD/LOP3/SHF)
#   localmem    thread-local memory (LDL/STL, all widths)
#   mma         tensor-core matrix multiply-accumulate (HMMA/IMMA)
#   packedhalf  packed half2 (HMUL2/HFMA2/HADD2/HSETP2)
#   predlogic   three-predicate logic (PLOP3.LUT) and carry chains
#   reuse       per-source `.reuse` decoration flags, varied independently per slot
#   sharedmem   shared memory (LDS/STS, all widths) and ATOMS
#   simd        SIMD video / byte-permute
#   warp        warp collectives (SHFL/VOTE/MATCH)
#   wide64      64-bit add/carry and wide moves (IADD3.X, MOV.64)
#
# Every one of these is hand-written and must compile: a failure here is a real error
# and stops the build (unlike ../src_synth/, whose generated sources are allowed to
# fail individually).
#
# Knobs (all optional):
#   ARCHS="sm_80 sm_120"   architectures (default: torch's own set; see ../gencode.sh)
#   LIBNAME=target_kernels output stem, -> $BIN/<LIBNAME>.so
#   OBJDIR=/path           where objects live (default ./.objs)
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
. "$SRC/../gencode.sh"          # -> BIN, KEPT, GENCODE
. "$SRC/../buildlib.sh"         # -> compile_one, compile_variant, link_objects

OBJ="${OBJDIR:-$SRC/.objs}"
OUT="$BIN/${LIBNAME:-target_kernels}.so"
mkdir -p "$OBJ"
NVCC_FLAGS="$GENCODE -c -Xcompiler -fPIC -std=c++17"

echo "building targets for:$KEPT"
echo "output: $OUT"

# target_ftz exists to emit the .FTZ forms, which are a *codegen-flag* variant rather
# than a source-level one — built precise it would just duplicate target_float. It is
# therefore excluded from the default loop and built below with the flags that make
# flush-to-zero the default.
for cu in "$SRC"/target_*.cu; do
    name="$(basename "$cu" .cu)"
    [ "$name" = "target_ftz" ] && continue
    echo "== $name =="
    compile_one "$cu" || exit 1
done

compile_variant "$SRC/target_ftz.cu"   target_ftz        --use_fast_math -ftz=true
# A fast-math build of the float target adds the .FTZ / approximate MUFU variants
# (FADD.FTZ, FFMA.FTZ, MUFU.RCP, ...) that the precise build does not emit.
compile_variant "$SRC/target_float.cu" target_float_fast --use_fast_math
# target_reuse is compiled precise by the loop above (FFMA/FADD/IMAD) and again here
# under fast-math, because the reuse-flag ambiguity it exists to break was measured on
# the .FTZ forms. Same operand-sharing shapes, two sets of mnemonics.
compile_variant "$SRC/target_reuse.cu" target_reuse_fast --use_fast_math -ftz=true

link_objects "$OUT"
