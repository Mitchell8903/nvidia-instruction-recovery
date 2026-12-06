"""Ground truth from the CUDA toolkit: fatbin extraction and nvdisasm parsing."""

from __future__ import annotations

import datetime as _dt
import hashlib
import re
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from scripts.records import Corpus, InstructionRecord, Provenance
from scripts.util import track, word_from_hex_pair

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


@dataclass(frozen=True)
class ToolkitInfo:
    nvcc: str
    nvdisasm: str
    toolkit_version: str      # e.g. "13.1.115"
    nvdisasm_version: str      # raw banner line


def detect() -> ToolkitInfo | None:
    """Toolkit paths and versions, or ``None`` if nvcc/nvdisasm are not on PATH."""
    nvcc, nvdisasm = shutil.which("nvcc"), shutil.which("nvdisasm")
    if nvcc is None or nvdisasm is None:
        return None
    nvcc_out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"release\s+[\d.]+,\s*V([\d.]+)", nvcc_out)
    toolkit_version = m.group(1) if m else "unknown"
    nvd_out = subprocess.run([nvdisasm, "--version"], capture_output=True, text=True, check=True).stdout
    nvdisasm_version = next(
        (ln.strip() for ln in nvd_out.splitlines() if re.search(r"release\s+[\d.]+,\s*V[\d.]+", ln)),
        nvd_out.strip().splitlines()[0] if nvd_out.strip() else "unknown",
    )
    return ToolkitInfo(nvcc, nvdisasm, toolkit_version, nvdisasm_version)


_INSN_RE = re.compile(
    r"/\*\s*(?P<addr>[0-9a-fA-F]+)\s*\*/\s*(?P<asm>.*?)\s*;"
    r"\s*/\*\s*(?P<low>0x[0-9a-fA-F]+)\s*\*/\s*$"
)
_HEX_ONLY_RE = re.compile(r"^\s*/\*\s*(?P<high>0x[0-9a-fA-F]+)\s*\*/\s*$")
_ADDR_MARKER_RE = re.compile(r"/\*\s*[0-9a-fA-F]+\s*\*/\s*\S")
_LABEL_DEF_RE = re.compile(r"^\s*(\.L_x_\d+)\s*:\s*$")
# Local branch target `(.L_x_N), rewritten to a numeric offset; other symbols are left.
_LOCAL_TGT_RE = re.compile(r"`\((\.L_x_\d+)\)")


class DisasmParseError(ValueError):
    """A line looks like an instruction but does not parse."""


def parse_disasm(text: str) -> list[InstructionRecord]:
    """Parse a full ``nvdisasm -c -hex`` dump into instruction records."""
    raw: list[tuple[int, str, int]] = []          # (addr, asm, word)
    label_addr: dict[str, int] = {}
    pending: list[str] = []
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        lm = _LABEL_DEF_RE.match(line)
        if lm:
            pending.append(lm.group(1))
            i += 1
            continue
        m = _INSN_RE.search(line)
        if not m:
            if _ADDR_MARKER_RE.search(line) and "0x" in line:
                raise DisasmParseError(f"unparseable instruction line: {line!r}")
            i += 1
            continue
        addr = int(m.group("addr"), 16)
        for lbl in pending:
            label_addr[lbl] = addr
        pending = []
        asm = re.sub(r"\s+", " ", m.group("asm")).strip()
        low = int(m.group("low"), 16)
        if i + 1 >= n:
            raise DisasmParseError(f"instruction at /*{addr:04x}*/ missing high-word line")
        hm = _HEX_ONLY_RE.match(lines[i + 1])
        if not hm:
            raise DisasmParseError(f"instruction at /*{addr:04x}*/ not followed by a hex line")
        raw.append((addr, asm, word_from_hex_pair(low, int(hm.group("high"), 16))))
        i += 2

    records: list[InstructionRecord] = []
    for addr, asm, word in raw:
        def _resolve(mo: re.Match) -> str:
            tgt = label_addr.get(mo.group(1))
            if tgt is None:
                return mo.group(0)
            off = tgt - (addr + 16)
            return f"`-0x{-off:x}`" if off < 0 else f"`0x{off:x}`"
        records.append(InstructionRecord(addr, _LOCAL_TGT_RE.sub(_resolve, asm), word))
    return records


class ToolkitUnavailable(RuntimeError):
    pass


def corpus_path(sm_version: str, toolkit_version: str, name: str | None = None) -> Path:
    """Path of a corpus: ``corpus/<sm>/<sm>__toolkit-<ver>[__name].json``."""
    stem = f"{sm_version}__toolkit-{toolkit_version}"
    if name:
        stem += f"__{name}"
    return CORPUS_DIR / sm_version / f"{stem}.json"


def _provenance(sm_version: str, tk: ToolkitInfo, source: str,
                dedup: bool = True) -> Provenance:
    return Provenance(
        sm_version=sm_version, toolkit_version=tk.toolkit_version,
        nvdisasm_version=tk.nvdisasm_version,
        generated_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        source=source, deduplicated=dedup,
    )


_FATBIN_MAGIC = b"\x50\xed\x55\xba"


def iter_fatbins(data: bytes, *, max_size: int = 80_000_000):
    """Yield candidate fatbins in ``data``, found by header magic."""
    for m in re.finditer(re.escape(_FATBIN_MAGIC), data):
        p = m.start()
        if p + 16 > len(data):
            continue
        header_size = struct.unpack_from("<H", data, p + 6)[0]
        fat_size = struct.unpack_from("<Q", data, p + 8)[0]
        total = header_size + fat_size
        if 0 < total <= max_size and p + total <= len(data):
            yield data[p : p + total]


def _cubins_for_arch(fatbin: bytes, sm_version: str, workdir: Path) -> list[Path]:
    # --extract-elf sm_120 also pulls sm_120a, so filter on the exact ".sm_120.cubin".
    tag = f".{sm_version}.cubin"
    fn = workdir / "fb.fatbin"
    fn.write_bytes(fatbin)
    listing = subprocess.run(["cuobjdump", "--list-elf", str(fn)],
                             capture_output=True, text=True).stdout
    if tag not in listing:
        return []
    for old in workdir.glob("*.cubin"):
        old.unlink()
    subprocess.run(["cuobjdump", "--extract-elf", sm_version, str(fn)],
                   capture_output=True, text=True, cwd=workdir)
    return sorted(p for p in workdir.glob("*.cubin") if p.name.endswith(tag))


def _collect_unique_cubins(data: bytes, sm_version: str, workdir: Path) -> list[bytes]:
    """Distinct cubins for ``sm_version`` in one binary, in order of appearance."""
    seen: dict[str, bytes] = {}
    for fatbin in track(iter_fatbins(data), desc="scan fatbins", unit="fatbin"):
        for cub in _cubins_for_arch(fatbin, sm_version, workdir):
            b = cub.read_bytes()
            seen.setdefault(hashlib.sha1(b).hexdigest(), b)
    return list(seen.values())


_PROVENANCE_MAX_NAMES = 12   # binaries named in the provenance note


def _binaries_in(source: Path) -> list[Path]:
    """Every file directly inside the directory ``source``, sorted."""
    if not source.is_dir():
        raise NotADirectoryError(
            f"{source} is not a directory; extract scans one directory of binaries "
            "(put the binary in a directory of its own if that is all you want)")
    return sorted(p for p in source.iterdir() if p.is_file())


def extract_corpus(
    source: Path, sm_version: str, *, tk: ToolkitInfo | None = None,
    n_cubins: int = 0, per_form_cap: int = 0, dedup: bool = True,
    signature_of=None, progress=print,
) -> Corpus:
    """Extract every ``sm_version`` cubin from a directory of binaries into one corpus."""
    tk = tk or detect()
    if tk is None:
        raise ToolkitUnavailable("CUDA toolkit not found; cannot extract corpus")
    if signature_of is None:
        def signature_of(asm: str):
            head = asm.split(" ", 2)
            mnem = head[1] if asm.startswith("@") else head[0]
            return (mnem, asm.count(","))

    binaries = _binaries_in(source)
    if not binaries:
        raise FileNotFoundError(f"no binaries in {source}; nothing to extract")
    seen: set[tuple[str, int]] = set()
    per_form: Counter = Counter()
    records: list[InstructionRecord] = []
    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td)
        merged: dict[str, bytes] = {}
        for b in binaries:
            before = len(merged)
            for blob in _collect_unique_cubins(b.read_bytes(), sm_version, workdir):
                merged.setdefault(hashlib.sha1(blob).hexdigest(), blob)
            if progress and len(binaries) > 1:
                progress(f"  {b.name}: +{len(merged) - before} new {sm_version} cubins")
        cubins = list(merged.values())
        if progress:
            progress(f"disassembling up to {len(cubins)} {sm_version} cubins "
                     f"from {len(binaries)} binar{'y' if len(binaries) == 1 else 'ies'}")
        # Empty stub cubins are skipped and do not count toward n_cubins.
        kept = 0
        bar = track(cubins, desc="disassemble cubins", unit="cubin")
        for blob in bar:
            if n_cubins and kept >= n_cubins:
                break
            cub = workdir / "sel.cubin"
            cub.write_bytes(blob)
            out = subprocess.run([tk.nvdisasm, "-c", "-hex", str(cub)],
                                 capture_output=True, text=True).stdout
            recs = list(parse_disasm(out))
            if not recs:
                continue
            kept += 1
            for rec in recs:
                key = (rec.asm, rec.word)
                if dedup and key in seen:
                    continue
                sig = signature_of(rec.asm)
                if per_form_cap and per_form[sig] >= per_form_cap:
                    continue
                seen.add(key)
                per_form[sig] += 1
                records.append(rec)
            bar.set_postfix(cubins=kept, records=len(records), forms=len(per_form))

    names = [b.name for b in binaries[:_PROVENANCE_MAX_NAMES]]
    if len(binaries) > _PROVENANCE_MAX_NAMES:
        names.append(f"+{len(binaries) - _PROVENANCE_MAX_NAMES} more")
    note = (f"{source.name}: {kept} cubins from {len(binaries)} binaries "
            f"[{', '.join(names)}]")
    return Corpus(_provenance(sm_version, tk, note, dedup), records)


def sample_records(
    binary: Path, sm_version: str, *, tk: ToolkitInfo | None = None,
    skip: int = 0, n: int = 0,
) -> list[InstructionRecord]:
    """All instructions of cubins ``[skip:skip+n]`` of one binary, not deduplicated."""
    tk = tk or detect()
    if tk is None:
        raise ToolkitUnavailable("CUDA toolkit not found; cannot sample records")
    data = binary.read_bytes()
    records: list[InstructionRecord] = []
    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td)
        cubins = _collect_unique_cubins(data, sm_version, workdir)
        chosen = cubins[skip:] if not n else cubins[skip : skip + n]
        for blob in chosen:
            cub = workdir / "e.cubin"
            cub.write_bytes(blob)
            out = subprocess.run([tk.nvdisasm, "-c", "-hex", str(cub)],
                                 capture_output=True, text=True).stdout
            records.extend(parse_disasm(out))
    return records
