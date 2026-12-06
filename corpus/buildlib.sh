#!/usr/bin/env bash
# Shared compile/link helpers for the corpus build scripts. Sourced, never executed:
#
#     SRC="$(cd "$(dirname "$0")" && pwd)"; . "$SRC/../gencode.sh"; . "$SRC/../buildlib.sh"
#
# Both builds produce ONE shared library from many .cu files, and a .so here is a
# *fatbin container*: one fatbin per translation unit, each holding that kernel's SASS
# for every architecture. That is all `extract` reads — the library is never loaded or
# run, and no GPU is needed to build or extract it.
#
# The caller sets OBJ (object directory) and NVCC_FLAGS (must include -c).

# Compile one .cu to $OBJ/<stem>.o, renaming its entry point to the file stem so that
# files which all declare the same entry point do not collide (see src_synth/build.sh).
# On failure prints "<stem>: <first error line>" and returns 1; the caller decides
# whether that is fatal. Skips work when the object is already newer than its source.
compile_one() {
    local cu="$1" name obj msg
    name="$(basename "$cu" .cu)"
    obj="$OBJ/$name.o"
    if [ -f "$obj" ] && [ "$obj" -nt "$cu" ]; then return 0; fi
    if msg="$(nvcc $NVCC_FLAGS -Dkernel_entry="$name" "$cu" -o "$obj" 2>&1)"; then
        return 0
    fi
    rm -f "$obj"
    echo "$name: $(echo "$msg" | grep -m1 error || echo 'compile failed')"
    return 1
}

# Compile one .cu under extra flags, to a chosen object name. Used for the flag-variant
# builds (fast math), where the same source has to yield a second, different fatbin.
compile_variant() {
    local cu="$1" name="$2"; shift 2
    echo "== $name ($*) =="
    nvcc $NVCC_FLAGS "$@" "$cu" -o "$OBJ/$name.o"
}

# Link every object in $OBJ into one .so at $1, and report what landed in it.
#
# g++, not nvcc: the object list has to go in a response file (tens of thousands of
# paths blow past ARG_MAX) and nvcc does not pass @file through to the host linker.
# Nothing here needs the CUDA runtime linked in — the .so exists to carry fatbins, not
# to be loaded — so plain g++ -shared is the right tool.
#
# --allow-multiple-definition: independent .cu files define colliding *host* symbols
# (two kernels with the same helper name, or one source built twice under different
# flags). Losing one of two duplicate host stubs costs nothing, because only the
# fatbins are ever read and every object keeps its own regardless of which stub won.
link_objects() {
    local out="$1" n
    find "$OBJ" -maxdepth 1 -name '*.o' | sort > "$OBJ/objects.rsp"
    n="$(wc -l < "$OBJ/objects.rsp")"
    [ "$n" -gt 0 ] || { echo "nothing compiled; not linking" >&2; return 1; }
    echo "linking $n objects -> $out"
    g++ -shared -fPIC -Wl,--allow-multiple-definition "@$OBJ/objects.rsp" -o "$out"
    echo "done -> $out ($(du -h "$out" | cut -f1))"
    for a in $KEPT; do
        printf '  %-8s %s fatbin images\n' "$a" \
            "$(cuobjdump --list-elf "$out" 2>/dev/null | grep -cE "\.$a\.cubin" || true)"
    done
}
