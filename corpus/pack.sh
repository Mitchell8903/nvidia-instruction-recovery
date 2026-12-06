#!/usr/bin/env bash
# Pack corpus/<sm>/ into the release archives (corpus/release/*.zip) and write corpus/SHA256SUMS.
set -euo pipefail

ALL_SMS=(sm_75 sm_80 sm_86 sm_90 sm_100 sm_120)
HERE="$(cd "$(dirname "$0")" && pwd)"       # corpus/
OUT="$HERE/release"
SUMS="$HERE/SHA256SUMS"
JOBS="${JOBS:-$(nproc)}"

sms=("$@"); [ ${#sms[@]} -eq 0 ] && sms=("${ALL_SMS[@]}")
mkdir -p "$OUT"; touch "$SUMS"
command -v python3 >/dev/null || { echo "error: python3 not found" >&2; exit 1; }

# Deterministic zip: sorted entries, fixed timestamp and permissions, deflate level 9,
# so re-packing the same files gives byte-identical archives (and the same checksums).
mkzip() {  # mkzip <asset> <files relative to corpus/...>
  python3 - "$@" <<'EOF'
import sys, zipfile, shutil, os
out, files = sys.argv[1], sorted(sys.argv[2:])
with zipfile.ZipFile(out + ".part", "w") as zf:
    for f in files:
        zi = zipfile.ZipInfo(f, date_time=(2026, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi._compresslevel = 9
        zi.external_attr = 0o644 << 16
        zi.create_system = 3
        zi.file_size = os.path.getsize(f)
        with open(f, "rb") as src, zf.open(zi, "w", force_zip64=zi.file_size > 2**31) as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
os.replace(out + ".part", out)
EOF
}

cd "$HERE"
pids=(); assets=()
for sm in "${sms[@]}"; do
  [ -d "$sm" ] || { echo "error: corpus/$sm not found" >&2; exit 1; }
  shopt -s nullglob
  core=("$sm"/*__recover.json "$sm"/*__holdout_*.json)
  abl=("$sm"/*__ablate_*.json)
  shopt -u nullglob
  [ ${#core[@]} -gt 0 ] && [ ${#abl[@]} -gt 0 ] || { echo "error: no files for $sm" >&2; exit 1; }
  for kind in core abl; do
    if [ $kind = core ]; then asset="$sm.zip"; set -- "${core[@]}"
    else asset="$sm-ablate.zip"; set -- "${abl[@]}"; fi
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    echo "== $asset ($# files)"
    mkzip "$OUT/$asset" "$@" & pids+=($!); assets+=("$asset")
  done
done
for p in "${pids[@]}"; do wait "$p"; done

for asset in "${assets[@]}"; do
  sum="$(sha256sum "$OUT/$asset" | cut -d' ' -f1)"
  { grep -v "  $asset\$" "$SUMS" || true; echo "$sum  $asset"; } | sort -k2 > "$SUMS.tmp"
  mv "$SUMS.tmp" "$SUMS"
  ls -lh "$OUT/$asset" | awk -v a="$asset" '{print "   " a ": " $5}'
done

echo "assets in $OUT; checksums in $SUMS"
