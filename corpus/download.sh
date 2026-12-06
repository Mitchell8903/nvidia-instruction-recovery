#!/usr/bin/env bash
# Download the per-arch corpus archives from the release, verify and unpack into corpus/<sm>/.
set -euo pipefail

CORPUS_URL="${CORPUS_URL:-https://github.com/Mitchell8903/nvidia-instruction-recovery/releases/download/corpus-v1}"
ALL_SMS=(sm_75 sm_80 sm_86 sm_90 sm_100 sm_120)

HERE="$(cd "$(dirname "$0")" && pwd)"       # corpus/
SUMS="$HERE/SHA256SUMS"
DL="$HERE/.download"

die() { echo "error: $*" >&2; exit 1; }

ablate=0; keep=0; sms=()
for a in "$@"; do
  case "$a" in
    --ablate) ablate=1 ;;
    --keep)   keep=1 ;;
    -h|--help) echo "usage: $0 [--ablate] [--keep] [sm_XX ...]   (default: all archs)"; exit 0 ;;
    sm_*)     sms+=("$a") ;;
    *)        die "unknown argument '$a' (see --help)" ;;
  esac
done
[ ${#sms[@]} -eq 0 ] && sms=("${ALL_SMS[@]}")

[ -f "$SUMS" ] || die "missing $SUMS"
if   command -v unzip   >/dev/null; then unpack() { unzip -q -o "$1" -d "$HERE"; }
elif command -v python3 >/dev/null; then unpack() { python3 -m zipfile -e "$1" "$HERE"; }
else die "need unzip or python3"; fi
if   command -v curl >/dev/null; then fetch() { curl -fL --retry 3 --progress-bar -o "$2" "$1"; }
elif command -v wget >/dev/null; then fetch() { wget -q --show-progress -O "$2" "$1"; }
else die "need curl or wget"; fi
if   command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum    >/dev/null; then sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
else die "need sha256sum or shasum"; fi

assets=()
for sm in "${sms[@]}"; do
  assets+=("$sm.zip")
  [ $ablate -eq 1 ] && assets+=("$sm-ablate.zip")
done

mkdir -p "$DL"
for f in "${assets[@]}"; do
  want="$(awk -v f="$f" '$2 == f { print $1 }' "$SUMS")"
  [ -n "$want" ] || die "$f is not listed in $SUMS"

  if [ -f "$DL/$f" ] && [ "$(sha "$DL/$f")" = "$want" ]; then
    echo "== $f (already downloaded)"
  else
    echo "== $f"
    fetch "$CORPUS_URL/$f" "$DL/$f.part"
    got="$(sha "$DL/$f.part")"
    [ "$got" = "$want" ] || { rm -f "$DL/$f.part"; die "$f checksum mismatch (got $got, want $want)"; }
    mv "$DL/$f.part" "$DL/$f"
  fi

  unpack "$DL/$f"
  [ $keep -eq 1 ] || rm -f "$DL/$f"
done
rmdir "$DL" 2>/dev/null || true

echo "done: ${sms[*]} unpacked into $HERE/<sm>/"
