#!/usr/bin/env bash
#
# extract_all.sh — extract one corpus per (source directory, architecture).
#
#   corpus/bin_recover/          -> corpus/<sm>/<sm>__toolkit-<ver>__recover.json
#   corpus/bin_holdout_hashcat/  -> ..__holdout_hashcat.json   (commented out below)
#   corpus/bin_holdout_llama/    -> ..__holdout_llama.json     (commented out below)
#   corpus/bin_holdout_blender/  -> ..__holdout_blender.json   (commented out below)
#
# Needs the CUDA toolkit and an active Python environment. Slow, especially llama.
# Note `extract` deduplicates by default; held-out corpora are measured undeduplicated,
# which `python -m scripts.coverage sweep` does for you.
#
# Usage:
#   scripts/extract_all.sh                 # every enabled source, all six arches
#   SM_LIST="sm_120" scripts/extract_all.sh   # override the arch list
#   EXTRA_ARGS="--per-form-cap 2000" scripts/extract_all.sh   # pass-through to extract
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SM_LIST="${SM_LIST:-sm_75 sm_80 sm_86 sm_90 sm_100 sm_120}"

EXTRA_ARGS="${EXTRA_ARGS:-}"

# source directory : corpus name
SOURCES=(
  "corpus/bin_recover:recover"
  # "corpus/bin_holdout_hashcat:holdout_hashcat"
  # "corpus/bin_holdout_llama:holdout_llama"
  # "corpus/bin_holdout_blender:holdout_blender"
)

fail=0
for entry in "${SOURCES[@]}"; do
  src="${entry%%:*}"
  name="${entry##*:}"
  if [ ! -d "$src" ]; then
    echo "!! skip: no such directory: $src" >&2
    fail=1
    continue
  fi
  for sm in $SM_LIST; do
    echo "==> extract $src  (arch=$sm, name=$name)"
    if python -m scripts.cli extract "$src" --sm "$sm" --name "$name" $EXTRA_ARGS; then
      echo "    ok: corpus/$sm/${sm}__toolkit-<ver>__${name}.json"
    else
      echo "!! FAILED: $src arch=$sm name=$name" >&2
      fail=1
    fi
  done
done

if [ "$fail" -ne 0 ]; then
  echo "extract_all: completed with one or more failures." >&2
  exit 1
fi
echo "extract_all: all corpora extracted."
