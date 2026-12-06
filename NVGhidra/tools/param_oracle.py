#!/usr/bin/env python3
"""Check the EIATTR decode in CudaKernelParams against cuobjdump.

NVIDIA does not document the `.nv.info.<kernel>` record layout, so the Java parser
is a hypothesis. `cuobjdump -elf` prints the same records symbolically, which makes
it an oracle in exactly the way `nvdisasm` is for instruction encodings: decode the
bytes ourselves, ask cuobjdump what they mean, and require the two to agree.

This mirrors the Java decode in CudaKernelParams.parse; if you change one, change
both and re-run this. Needs the CUDA toolkit (cuobjdump + nvcc); it is skipped, not
failed, when the toolkit is absent.

    python3 tools/param_oracle.py                     # build the probe for every arch
    python3 tools/param_oracle.py sm_90 sm_120        # only these
    python3 tools/param_oracle.py --binary path/to/a.out
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "param_probe.cu")
DEFAULT_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]

# -- record encoding (must match CudaKernelParams) ---------------------------
RECORD_HEADER = 4
EIFMT_SVAL = 4
EIATTR_PARAM_CBANK = 0x0A
EIATTR_KPARAM_INFO = 0x17
SIZE_SHIFT = 18


def elf_sections(data: bytes):
    """Yield (name, body) for each section of a 64-bit little-endian ELF."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)

    def header(i: int):
        off = shoff + i * shentsize
        name, _typ, _flags, _addr, offset, size = struct.unpack_from("<IIQQQQ", data, off)
        return name, offset, size

    _, str_off, str_size = header(shstrndx)
    strtab = data[str_off:str_off + str_size]
    for i in range(shnum):
        name_off, offset, size = header(i)
        name = strtab[name_off:strtab.index(b"\0", name_off)].decode()
        yield name, data[offset:offset + size]


def parse_nv_info(blob: bytes):
    """Return (base, window_size, [(ordinal, offset, size)]) or None."""
    params, base, window = [], None, 0
    i = 0
    while i + RECORD_HEADER <= len(blob):
        fmt, attr = blob[i], blob[i + 1]
        (field,) = struct.unpack_from("<H", blob, i + 2)
        payload_at = i + RECORD_HEADER
        # Every record header is 4 bytes; only EIFMT_SVAL carries a payload after
        # it. Treating the no-payload formats as 2 bytes desynchronises the walk.
        payload_len = field if fmt == EIFMT_SVAL else 0
        if fmt not in (1, 2, 3, 4) or payload_at + payload_len > len(blob):
            return None
        if attr == EIATTR_KPARAM_INFO and payload_len >= 12:
            _index, ordinal, offset, packed = struct.unpack_from("<IHHI", blob, payload_at)
            params.append((ordinal, offset, packed >> SIZE_SHIFT))
        elif attr == EIATTR_PARAM_CBANK and payload_len >= 8:
            _sec, packed = struct.unpack_from("<II", blob, payload_at)
            base, window = packed & 0xFFFF, (packed >> 16) & 0xFFFF
        i = payload_at + payload_len
    if base is None or not params:
        return None
    return base, window, sorted(params)


def ours(cubins: list[str]) -> dict:
    out = {}
    for path in cubins:
        with open(path, "rb") as fh:
            data = fh.read()
        for name, body in elf_sections(data):
            if not name.startswith(".nv.info.") or ".merc" in name:
                continue
            parsed = parse_nv_info(body)
            if parsed:
                out[name[len(".nv.info."):]] = parsed
    return out


def oracle(binary: str) -> dict:
    """What cuobjdump says the same records mean."""
    text = subprocess.run(["cuobjdump", "-elf", binary],
                          capture_output=True, text=True).stdout
    result, kernel = {}, None
    for line in text.splitlines():
        m = re.match(r"^\.nv\.info\.(\S+)$", line)
        if m and ".merc" not in line:
            kernel = m.group(1)
            result[kernel] = [None, 0, []]
        if kernel is None:
            continue
        m = re.search(r"Ordinal : (\w+)\s+Offset\s+: (\w+)\s+Size\s+: (\w+)", line)
        if m:
            result[kernel][2].append(tuple(int(g, 16) for g in m.groups()))
        m = re.search(r"Value:\s+0x\w+ (0x\w+)\s*$", line)
        if m and result[kernel][0] is None and len(m.group(1)) > 6:
            packed = int(m.group(1), 16)
            result[kernel][0] = packed & 0xFFFF
            result[kernel][1] = (packed >> 16) & 0xFFFF
    return {k: (v[0], v[1], sorted(v[2])) for k, v in result.items() if v[2]}


def compare(binary: str, cubins: list[str], label: str) -> bool:
    mine, theirs = ours(cubins), oracle(binary)
    if not theirs:
        print(f"{label}: no kernels with parameters found -- nothing to compare")
        return False
    ok = True
    for kernel in sorted(theirs):
        if mine.get(kernel) != theirs[kernel]:
            ok = False
            print(f"  MISMATCH {kernel}\n    oracle {theirs[kernel]}\n    ours   {mine.get(kernel)}")
    bases = {v[0] for v in theirs.values()}
    print(f"{label}: {'PASS' if ok else 'FAIL'}  kernels={len(theirs)}  "
          f"param_base={{{', '.join(hex(b) for b in sorted(bases))}}}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archs", nargs="*", default=[], help="architectures to build the probe for")
    ap.add_argument("--binary", help="check an existing binary instead of building the probe")
    args = ap.parse_args()

    if not shutil.which("cuobjdump"):
        print("cuobjdump not found (CUDA toolkit absent) -- skipping", file=sys.stderr)
        return 0

    with tempfile.TemporaryDirectory() as work:
        def cubins_of(binary: str) -> list[str]:
            out = os.path.join(work, "cubins_" + os.path.basename(binary))
            os.makedirs(out, exist_ok=True)
            subprocess.run(["cuobjdump", "-xelf", "all", os.path.abspath(binary)],
                           cwd=out, capture_output=True)
            return glob.glob(os.path.join(out, "*.cubin"))

        if args.binary:
            return 0 if compare(args.binary, cubins_of(args.binary),
                                os.path.basename(args.binary)) else 1

        if not shutil.which("nvcc"):
            print("nvcc not found -- pass --binary to check a prebuilt binary", file=sys.stderr)
            return 0
        failed = 0
        for arch in (args.archs or DEFAULT_ARCHS):
            binary = os.path.join(work, f"probe_{arch}")
            build = subprocess.run(["nvcc", "-arch", arch, "-o", binary, PROBE],
                                   capture_output=True, text=True)
            if build.returncode:
                print(f"{arch}: build failed -- {build.stderr.strip().splitlines()[-1:]}")
                failed += 1
                continue
            if not compare(binary, cubins_of(binary), arch):
                failed += 1
        print("---")
        print("all architectures agree with cuobjdump" if not failed
              else f"{failed} architecture(s) disagree")
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
