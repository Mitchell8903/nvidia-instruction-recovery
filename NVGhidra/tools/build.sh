#!/usr/bin/env bash
# Build the NVGhidra extension into dist/ WITHOUT gradle.
#
# Does end to end what `gradle` would, using only the JDK and Ghidra's bundled
# sleigh compiler:
#   1. (re)generate one SLEIGH .slaspec per architecture, plus the .ldefs that
#      declares them as language variants of the NVIDIA_SASS processor
#   2. compile each .slaspec to its .sla
#   3. compile the loader + cross-reference analyzer against the Ghidra jars
#      + aircompressor
#   4. stage the module (manifest, properties, lib/, data/, scripts, tools)
#   5. zip it into dist/ghidra_<ver>_PUBLIC_<date>_NVGhidra.zip
#
# Install the result via Ghidra -> File -> Install Extensions -> +, then restart.
#
# Requires GHIDRA_INSTALL_DIR (Ghidra 12.x) and a JDK. No CUDA toolkit, no gradle.
# By default every arch with recovered tables becomes a variant; narrow it with
# SM="sm_90 sm_120". Set the bytecode target with JAVA_RELEASE=NN.
set -euo pipefail

: "${GHIDRA_INSTALL_DIR:?set GHIDRA_INSTALL_DIR to a Ghidra install}"
GH="$GHIDRA_INSTALL_DIR"
JAVA_RELEASE="${JAVA_RELEASE:-21}"                 # Ghidra 12.x runs on Java 21

HERE="$(cd "$(dirname "$0")/.." && pwd)"           # NVGhidra/
REPO="$(cd "$HERE/.." && pwd)"                      # project root
LANGDIR="$HERE/data/languages"
SM="${SM:-all}"                                     # 'all' = every arch with tables
VER="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' "$GH/Ghidra/application.properties" | head -1)"
AIRCOMP="$(ls "$HERE"/lib/aircompressor-*.jar | head -1)"   # zstd decoder for fatbins
CP="$(find "$GH/Ghidra" -name '*.jar' | tr '\n' ':')$AIRCOMP"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
MOD="$STAGE/NVGhidra"                     # zip's top-level dir

echo "== 1. generate SLEIGH variant(s) from tables/ (SM=$SM) =="
# Stale specs from an earlier, wider build would otherwise be listed in the
# regenerated .ldefs and shipped without a matching .sla.
rm -f "$LANGDIR"/sm_*.slaspec "$LANGDIR"/sm_*.sla "$LANGDIR"/*.ldefs
( cd "$REPO" && python3 -m scripts.cli sleigh --sm $SM )

echo "== 2. compile each .slaspec -> .sla =="
for spec in "$LANGDIR"/sm_*.slaspec; do
    echo "   $(basename "$spec")"
    bash "$GH/support/sleigh" "$spec" >/dev/null
done

echo "== 3. compile loader + analyzer (Java $JAVA_RELEASE) =="
mkdir -p "$MOD/lib" "$STAGE/cls"
javac -proc:none --release "$JAVA_RELEASE" -classpath "$CP" -d "$STAGE/cls" \
    "$HERE"/src/main/java/nvidiasass/*.java
( cd "$STAGE/cls" && jar cf "$MOD/lib/NVGhidra.jar" nvidiasass )
( cd "$HERE" && jar cf "$MOD/lib/NVGhidra-src.zip" src/main/java )
cp "$AIRCOMP" "$MOD/lib/"

echo "== 4. stage module =="
cp "$HERE/Module.manifest" "$HERE/README.md" "$HERE/LICENSE.txt" "$MOD/"
sed "s/@extversion@/$VER/" "$HERE/extension.properties" > "$MOD/extension.properties"
for d in data ghidra_scripts tools; do
    cp -r "$HERE/$d" "$MOD/$d"
done
find "$MOD" -name __pycache__ -type d -prune -exec rm -rf {} +

echo "== 5. zip -> dist/ =="
ZIP="ghidra_${VER}_PUBLIC_$(date +%Y%m%d)_NVGhidra.zip"
mkdir -p "$HERE/dist"
rm -f "$HERE/dist"/*_NVGhidra.zip   # keep one build in dist/
( cd "$STAGE" && zip -qr "$HERE/dist/$ZIP" NVGhidra )

VARIANTS="$(cd "$LANGDIR" && ls sm_*.sla | sed 's/\.sla$//' | tr '\n' ' ')"
echo "built dist/$ZIP ($(du -h "$HERE/dist/$ZIP" | cut -f1)); variants: $VARIANTS"
