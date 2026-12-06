"""Instruction records and the corpus that holds them."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from scripts.util import word_from_hex_pair, word_to_hex_pair

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class InstructionRecord:
    """One ground-truth pair: normalized disassembly and its 128-bit word."""

    addr: int
    asm: str
    word: int

    def to_json(self) -> dict:
        low, high = word_to_hex_pair(self.word)
        return {
            "addr": self.addr,
            "asm": self.asm,
            "word": [f"{low:#018x}", f"{high:#018x}"],  # low first, as nvdisasm prints
        }

    @classmethod
    def from_json(cls, obj: dict) -> "InstructionRecord":
        low_s, high_s = obj["word"]
        return cls(
            addr=int(obj["addr"]),
            asm=str(obj["asm"]),
            word=word_from_hex_pair(int(low_s, 16), int(high_s, 16)),
        )


@dataclass(frozen=True)
class Provenance:
    """Where a corpus came from; encodings can shift between toolkit releases."""

    sm_version: str
    toolkit_version: str
    nvdisasm_version: str
    generated_utc: str
    source: str
    deduplicated: bool = True

    def to_json(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, obj: dict) -> "Provenance":
        # Older corpora lack later fields; they fall back to the defaults.
        return cls(**{f.name: obj[f.name] for f in dataclasses.fields(cls)
                      if f.name in obj})


@dataclass
class Corpus:
    provenance: Provenance
    instructions: list[InstructionRecord] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "provenance": self.provenance.to_json(),
            "instructions": [r.to_json() for r in self.instructions],
        }

    @classmethod
    def from_json(cls, obj: dict) -> "Corpus":
        if obj.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported corpus schema_version: {obj.get('schema_version')}")
        return cls(
            provenance=Provenance.from_json(obj["provenance"]),
            instructions=[InstructionRecord.from_json(r) for r in obj["instructions"]],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Corpus":
        return cls.from_json(json.loads(Path(path).read_text()))
