#!/usr/bin/env python
"""Synthesize a minimal cubin (a CUDA ELF with one executable .text section) from
a committed corpus JSON, plus the matching expected disassembly.

The cubin exercises the CubinLoader end to end without a CUDA toolkit: the SASS
bytes come straight from the ground-truth corpus, and the expected text is what
nvdisasm produced for those same words. Usage:

    python make_test_cubin.py [--sm sm_120] <corpus.json> <out.cubin> <expected.txt> [max_instrs]

``--sm`` only stamps the ELF's e_flags, which is how the loader tells a
standalone cubin's architecture and so which language variant to pre-select. It
must match the corpus the words came from; nothing here validates that.

Instructions are de-duplicated by a coarse operand skeleton so a small cubin
still covers many distinct forms.
"""
from __future__ import annotations

import argparse
import json
import re
import struct


def skeleton(asm: str) -> str:
    """Mnemonic plus operand shape, with register indices and immediates masked,
    used only to pick a diverse subset."""
    asm = re.sub(r"@!?U?P\w+\s+", "", asm)  # drop guard predicate
    asm = re.sub(r"\bU?R\d+\b", "R", asm)
    asm = re.sub(r"\bU?P\d+\b", "P", asm)
    asm = re.sub(r"0x[0-9a-fA-F]+", "I", asm)
    asm = re.sub(r"-?\d+", "N", asm)
    return asm.strip()


def e_flags(sm: str) -> int:
    """CUDA ELF e_flags for an arch. Bits [15:8] hold the SM version, which is the
    only part the loader reads; the rest is copied from real toolkit output (the
    low byte differs by generation and nothing consumes it here)."""
    if not sm.startswith("sm_") or not sm[3:].isdigit():
        raise SystemExit(f"not an SM version: {sm!r} (expected e.g. sm_120)")
    n = int(sm[3:])
    return 0x06000000 | (n << 8) | (0x02 if n >= 100 else 0x04)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sm", default="sm_120", help="arch to stamp into e_flags (default sm_120)")
    ap.add_argument("corpus")
    ap.add_argument("out_cubin")
    ap.add_argument("out_expected")
    ap.add_argument("cap", nargs="?", type=int, default=500,
                    help="max instructions to emit (default 500)")
    args = ap.parse_args()
    corpus, out_cubin, out_expected, cap = (
        args.corpus, args.out_cubin, args.out_expected, args.cap)

    data = json.load(open(corpus))
    seen: set[str] = set()
    words: list[bytes] = []
    texts: list[str] = []
    for ins in data["instructions"]:
        sk = skeleton(ins["asm"])
        if sk in seen:
            continue
        seen.add(sk)
        low, high = (int(x, 16) for x in ins["word"])
        words.append(struct.pack("<QQ", low, high))
        texts.append(ins["asm"])
        if len(words) >= cap:
            break

    sass = b"".join(words)
    open(out_expected, "w").write("\n".join(texts) + "\n")

    strtab = b"\x00.text\x00.shstrtab\x00"
    text_off = 64
    str_off = text_off + len(sass)
    shoff = str_off + len(strtab)
    shoff += (-shoff) % 8  # 8-byte align the section headers

    def sh(name, typ, flags, addr, off, size, align):
        return struct.pack("<IIQQQQIIQQ", name, typ, flags, addr, off, size, 0, 0, align, 0)

    sections = (
        sh(0, 0, 0, 0, 0, 0, 0)
        + sh(strtab.index(b".text"), 1, 0x6, 0, text_off, len(sass), 128)   # PROGBITS|ALLOC|EXEC
        + sh(strtab.index(b".shstrtab"), 3, 0, 0, str_off, len(strtab), 1)  # STRTAB
    )

    eh = bytearray(64)
    eh[0:8] = bytes([0x7F, 0x45, 0x4C, 0x46, 2, 1, 1, 0])  # ELF64 LE
    struct.pack_into("<H", eh, 16, 2)     # e_type = ET_EXEC
    struct.pack_into("<H", eh, 18, 190)   # e_machine = EM_CUDA
    struct.pack_into("<I", eh, 20, 1)     # e_version
    struct.pack_into("<Q", eh, 40, shoff)  # e_shoff
    struct.pack_into("<I", eh, 48, e_flags(args.sm))   # e_flags: SM in bits [15:8]
    struct.pack_into("<H", eh, 52, 64)    # e_ehsize
    struct.pack_into("<H", eh, 58, 64)    # e_shentsize
    struct.pack_into("<H", eh, 60, 3)     # e_shnum
    struct.pack_into("<H", eh, 62, 2)     # e_shstrndx

    blob = bytearray(shoff)
    blob[0:64] = eh
    blob[text_off:text_off + len(sass)] = sass
    blob[str_off:str_off + len(strtab)] = strtab
    blob += sections
    open(out_cubin, "wb").write(blob)
    print(f"wrote {out_cubin}: {args.sm}, {len(words)} instrs ({len(seen)} distinct forms), "
          f"{len(blob)} bytes; expected -> {out_expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
