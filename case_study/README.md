# Case study: host–device memory-safety analysis

Each testcase is a small CUDA program containing exactly one known memory-safety
defect. A GhidraMCP analysis agent is driven over each binary under three visibility
conditions — **device-only**, **host-only**, and **host+device** — with an identical
prompt, and we measure how many defects each condition surfaces. The hypothesis:
defects whose cause and symptom straddle the CPU–GPU boundary are only reliably found
when both binaries are visible together.

33 testcases × 3 conditions × 3 repetitions = **297 analysis runs**. A defect counts as
detected in a condition when at least 2 of its 3 repetitions return `vulnerable`.

The testcases are CUSAFE's complete security-evaluation suite (Lu, Zhang, Zhang, Wang,
Guo — *Capturing Memory Corruption on NVIDIA GPUs*, USENIX Security 2026), figshare DOI
[10.6084/m9.figshare.30821396](https://doi.org/10.6084/m9.figshare.30821396). The `.cu`
sources are reused unmodified and the ids kept verbatim; only the build is replaced —
stock `nvcc` for `sm_120` (toolkit 13.1.115) instead of CUSAFE's custom LLVM tree.

## Layout

```
manifest.csv         ground truth: one row per testcase
prompt.md            the canonical prompt given to the agent
build.sh             compile every testcase for sm_120 with stock nvcc
testcases/<id>/      the .cu source and, after building, the host binary
harness/             run_case_study.py (the experiment), analyze_stats.py (grading)
results/             one directory per run, plus runs.csv
```

## Re-running it

```bash
./build.sh                                        # all 33 for sm_120

export GHIDRA_INSTALL_DIR=~/tools/ghidra_12.1.2_PUBLIC
python3 harness/run_case_study.py --dry-run       # plan + provenance, runs nothing
python3 harness/run_case_study.py --skip-agent    # exercise every cell, no tokens
python3 harness/run_case_study.py                 # the experiment

python3 harness/analyze_stats.py                  # grading + statistics report
python3 harness/analyze_stats.py --json stats.json
```

`run_case_study.py` builds each condition's Ghidra project, starts a throwaway Ghidra
with the MCP plugin, runs the prompt through `claude -p`, and writes each run's reply,
transcript, and provenance under `results/`. `runs.csv` records the agent's answers
verbatim — normalizing them onto the manifest's labels is `analyze_stats.py`'s job.
