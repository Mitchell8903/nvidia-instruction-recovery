# nvidia-instruction-recovery

This project automatically recovers the instruction encodings of NVIDIA's **SASS** ISA by searching over `(assembly, raw_bytes)` pairs from the CUDA disassembler (`nvdisasm`). Each pair constrains how operands, opcodes, modifiers and control bits map into the word. The output is machine-readable per-form encoding tables, a table-driven assembler/disassembler, and a Ghidra processor module built from those tables.

The pipeline holds no per-instruction knowledge, so a new GPU generation needs only a new corpus, unless the instruction format itself changes.

> Not an official NVIDIA project. It is not affiliated with, endorsed by, or supported by NVIDIA Corporation. NVIDIA and CUDA are trademarks of NVIDIA Corporation.

**If you are interested in just the Ghidra Extension, see [NVGhidra](NVGhidra/README.md)**

## Usage

### 0. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # the engine itself only needs PyYAML
```

Download the cached corpora (needs `unzip` or `python3`). With them, every step except `extract` runs without the CUDA toolkit or the source binaries, so steps 1 and 2 can be skipped.

```bash
bash corpus/download.sh                    # all archs: recover + holdout corpora
bash corpus/download.sh sm_90 sm_120       # only these archs
bash corpus/download.sh --ablate sm_120    # also the ablate_* corpora (step 7 only)
```

### 1. Build the recovery inputs (optional, needs `nvcc`)

The targeted and synthetic kernels compile into `corpus/bin_recover/`. No GPU is needed.

| script | options | output |
|---|---|---|
| `corpus/src_targeted/build.sh` | `ARCHS` | `bin_recover/target_kernels.so` |
| `corpus/src_synth/build.sh` | `ARCHS`, `JOBS` | `bin_recover/synth_kernels.so` |

```bash
ARCHS="sm_90 sm_120" bash corpus/src_targeted/build.sh
```

### 2. `extract` a corpus (needs toolkit)

Scans one directory of binaries into `corpus/<sm>/<sm>__toolkit-<ver>__<name>.json`.

| argument | meaning |
|---|---|
| `source` | directory to scan (default `corpus/bin_recover/`) |
| `--name` | corpus name, keeps corpora from different directories apart |
| `--no-dedup` | keep repeated `(assembly, word)` pairs, use for held-out corpora |
| `--n-cubins N` | only the first N cubins (default all) |
| `--per-form-cap N` | cap samples per form signature (default unlimited) |

```bash
python -m scripts.cli extract corpus/bin_recover/ --sm sm_120 --name recover
python -m scripts.cli extract corpus/bin_holdout_llama/ --sm sm_120 --name holdout_llama --no-dedup
```

`scripts/extract_all.sh` runs the recovery extraction for all six architectures (`SM_LIST` and `EXTRA_ARGS` override the arch list and pass extra flags).

### 3. `recover` encoding tables

Writes `tables/<sm>/` from one corpus.

| argument | meaning |
|---|---|
| `--corpus` | corpus JSON, required once `corpus/<sm>/` holds more than one |
| `--min-samples N` | skip forms with fewer samples (default 2) |

```bash
python -m scripts.cli recover --sm sm_120 \
    --corpus corpus/sm_120/sm_120__toolkit-13.1.115__recover.json
```

### 4. `evaluate` coverage against `nvdisasm`

| argument | meaning |
|---|---|
| `--corpus` | corpus to score, name a held-out one to measure generalization |
| `--binary` | score cubins pulled straight from a binary instead (needs toolkit) |
| `--skip N`, `--n-cubins N` | window of cubins to use with `--binary` |

```bash
python -m scripts.cli evaluate --sm sm_120 \
    --corpus corpus/sm_120/sm_120__toolkit-13.1.115__holdout_llama.json
```

### 5. `attribute` held-out misses

Splits each miss into corpus limited, grammar limited or fundamental. Takes the same `--corpus`, `--binary`, `--skip` and `--n-cubins` arguments as `evaluate`. The corpus must be one the tables were not recovered from.

```bash
python -m scripts.cli attribute --sm sm_120 \
    --corpus corpus/sm_120/sm_120__toolkit-13.1.115__holdout_llama.json
```

### 6. Paper numbers with `scripts.coverage`

`sweep` runs extract, recover and evaluate for each arch against every held-out domain and writes `results/coverage_sweep.json`. `matrix` decodes each arch's held-out corpora with every arch's tables and writes `results/coverage_matrix.json`.

| argument | meaning |
|---|---|
| `sm ...` | architectures (default the six well-sampled ones) |
| `--domains d ...` | held-out domains (default every `corpus/bin_holdout_<domain>/`) |
| `--min-samples N` | sweep only, passed to `recover` |
| `--reuse-corpora` | sweep only, skip extraction where the corpus JSON exists |
| `--no-extract` | sweep only, use `corpus/<sm>/` as is, no toolkit needed |
| `--average` | matrix only, pool all domains into one matrix |

```bash
python -m scripts.coverage sweep --no-extract
python -m scripts.coverage matrix sm_90 sm_100 sm_120 --average
```

`python -m scripts.miss_breakdown` then ranks held-out misses per mnemonic into `results/miss_breakdown.json` (`--archs`, `--domains`, `--top N`, `--out`).

```bash
python -m scripts.miss_breakdown --archs sm_120 --top 12
```

### 7. `ablate` corpus composition

Measures which recovery sources buy coverage, over the compositions `real`, `synth`, `real_synth` and `full`. It has three stages, each taking `sm ...` and `--compositions name ...`.

| stage | extra arguments | does |
|---|---|---|
| `prepare` | `--dry-run` | extract one recovery corpus per composition (needs toolkit) |
| `run` | `--min-samples`, `--metrics`, `--layout arch\|metric`, `--no-resume` | recover and evaluate each, into `results/ablation_results.json` |
| `table` | `--metrics`, `--layout` | rebuild the table view from saved results |

```bash
python -m scripts.cli ablate prepare sm_120
python -m scripts.cli ablate run sm_120 --metrics coverage corpus grammar
```

### 8. `sleigh` and the Ghidra extension

`sleigh` emits one `.slaspec` per arch plus the shared `.ldefs`.

| argument | meaning |
|---|---|
| `--sm SM ...` | one or more archs, or `all` for every arch with tables |
| `--tables` | tables dir for a single `--sm` (default `tables/<sm>`) |
| `-o`, `--out-dir` | output dir (default `NVGhidra/data/languages`) |

```bash
python -m scripts.cli sleigh --sm all
GHIDRA_INSTALL_DIR=/opt/ghidra NVGhidra/tools/build.sh   # zip in dist/
```

`tools/build.sh` runs `sleigh` itself, so the first line is only needed to inspect the specs. It accepts `SM` and `JAVA_RELEASE`. The extension's checks (`smoke_test.sh`, `link_test.sh`, `param_test.sh`, `param_oracle.py`) live in the same directory and are described in its README.

## Layout

```
scripts/             the engine (one package)
  util.py            128-bit word convention (bit 0 = LSB) + progress bars
  records.py         Corpus / InstructionRecord / Provenance
  oracle.py          toolkit detection, nvdisasm parsing, fatbin extraction
  grammar.yaml       declarative operand grammar, the only place operand kinds live
  grammar.py         interpreter for grammar.yaml (classify / render)
  text.py            instruction parser + immediate codecs
  recover.py         field localization + recovery engine
  codec.py           table-driven assembler/disassembler + round-trip harness
  sleigh.py          emit a SLEIGH .slaspec per arch + the .ldefs
  cli.py             command-line entry points
  coverage.py        coverage benchmarking drivers (sweep / matrix)
  ablate.py          corpus-composition ablation
  miss_breakdown.py  per-mnemonic held-out misses
  extract_all.sh     extract the recovery corpus for every arch
corpus/              gitignored except the build sources below
  gencode.sh, buildlib.sh  shared arch selection + compile helpers for the builds
  download.sh, pack.sh, SHA256SUMS  fetch / pack the release archives of <sm>/
  src_targeted/      hand-written kernels, one per instruction-family gap
  src_synth/         ~19.8k generated kernels + build.sh
  bin_recover/       recovery binaries (torch_cuda.so + the two built .so files)
  bin_holdout_*/     held-out binaries (hashcat, llama, blender)
  bin_ablate_*/      symlink dirs made by `ablate prepare`
  <sm>/              cached corpora, one JSON per source directory
tables/<sm>/         recovered encodings (generated, checked in) + _coverage.json
results/             sweep, matrix, ablation and miss-breakdown JSON
case_study/          host-device memory-safety evaluation (see its README)
NVGhidra/  Ghidra extension consuming tables/<sm>
  src/, ghidra_scripts/, data/  loader + analyzers, headless scripts, SLEIGH specs
```

## License

Copyright 2026 Mitchell Petingola. Licensed under the [Apache License, Version 2.0](LICENSE).
