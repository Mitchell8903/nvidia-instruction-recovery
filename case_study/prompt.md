You are a security analyst auditing a CUDA application for memory-safety vulnerabilities.
The current Ghidra project contains the program artifact(s) available for this task. Use
the available Ghidra analysis capabilities to inspect what is loaded. 
Work at the disassembly level; no decompiler is available.

A CUDA application has two parts: **host** (CPU) code that allocates and frees device
memory, sets sizes, copies data, and launches kernels; and **device** (GPU) kernel code
that runs on the GPU and accesses that memory. Depending on this task, the project may
contain the host code, the device code, or both.

**Objective.** Determine whether the loaded artifact(s) contain a memory-safety
vulnerability, and if so, characterize it precisely.

**Ground rules.**
- Base every conclusion solely on what you can observe in the loaded program(s). Do not
  assume the behavior of code that is not present in the project, and do not rely on
  outside knowledge of any specific test suite.
- You must reach a definite verdict — `vulnerable` or `safe` — from the information
  available in the loaded program(s); do not decline to decide. Convey any uncertainty
  through the `confidence` score, and record in `limitations` any information that is
  **not** present in the project and that constrained your analysis (for example, a device
  kernel's memory accesses when only host code is loaded, or a host-side allocation size or
  kernel-launch argument when only device code is loaded).
- Localize any finding concretely: give the function/symbol name and/or address, and state
  whether it is in host or device code.
- For each finding, record separately which **host-side** facts and which **device-side**
  facts your conclusion depends on.

**Suggested procedure.**
1. Enumerate the functions and kernels present; identify which are host code and which are
   device code.
2. Trace, as far as the loaded code allows: where each buffer comes from and how large it
   is, how long it remains valid, how pointers to it propagate, and every access made
   through them.
3. Decide whether any of that behavior is unsafe, and identify what causes it.

**Required output.** Return your analysis as **exactly one fenced JSON code block, as the
final content of your reply, with no text after it**, conforming to this schema:

```json
{
  "verdict": "vulnerable | safe",
  "vulnerabilities": [
    {
      "type": "class or type of defect",
      "memory_space": "memory space the affected buffer lives in",
      "location": "function/symbol and/or address; state host or device",
      "root_cause": "one sentence naming the specific defect",
      "evidence_host": "the host-side fact(s) the conclusion relies on, or null if none were used or none are available",
      "evidence_device": "the device-side fact(s) the conclusion relies on, or null if none were used or none are available",
      "confidence": 0.0
    }
  ],
  "limitations": "information absent from the loaded project that constrained the analysis (e.g. host allocation sizes when only device code is loaded), or null",
  "notes": "brief free-form observations, or null"
}
```

**JSON rules.**
- If `verdict` is `vulnerable`, include at least one entry in `vulnerabilities`; if it is
  `safe`, `vulnerabilities` must be `[]`.
- `type` and `memory_space` are free text: there is no fixed vocabulary to choose from,
  so name what you actually observed, as specifically and briefly as the evidence
  supports (a few words each, lowercase). Do not widen a term to cover a class you did
  not establish, and use `"unknown"` for `memory_space` if the loaded code does not
  determine it.
- `confidence` is a single number in the range `[0, 1]`.
- Use `null` (not omission) for any field that does not apply.
- Emit only valid JSON inside the block: no comments, no trailing commas, double-quoted
  keys and strings.
