#!/usr/bin/env bash
# Shared architecture selection for the corpus build scripts. Sourced, never executed:
#
#     SRC="$(cd "$(dirname "$0")" && pwd)"; . "$SRC/../gencode.sh"
#
# Sets, for the caller:
#   BIN      corpus/bin_recover/ — where built binaries land. Probes and synthetic
#            kernels are recovery inputs, so they belong in the directory `extract`
#            scans to build the recovery corpus, never in a bin_holdout_* one (which
#            must stay code the tables were not recovered from).
#   KEPT     the architectures actually built, space-separated
#   GENCODE  the matching -gencode flags
#
# By default the architectures are the SAME ones torch_cuda.so targets (auto-detected
# from the binary already sitting in bin_recover/), floored at sm_70 — the first
# 128-bit ISA, and the oldest this project models. Override with e.g.
#   ARCHS="sm_80 sm_90 sm_120" bash corpus/src_synth/build.sh

BIN="$(cd "$SRC/../bin_recover" && pwd)"

if [ -z "${ARCHS:-}" ] && [ -f "$BIN/torch_cuda.so" ]; then
    ARCHS="$(cuobjdump --list-elf "$BIN/torch_cuda.so" 2>/dev/null \
             | grep -oE 'sm_[0-9]+[a-z]?' | sort -u | tr '\n' ' ')"
fi
ARCHS="${ARCHS:-sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120}"

GENCODE=""
KEPT=""
for a in $ARCHS; do
    major="${a#sm_}"; major="${major%%[a-z]}"
    if [ "$major" -ge 70 ]; then
        cc="${a#sm_}"
        GENCODE="$GENCODE -gencode arch=compute_${cc},code=sm_${cc}"
        KEPT="$KEPT $a"
    fi
done
