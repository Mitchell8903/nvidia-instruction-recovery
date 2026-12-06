# NVGhidra

> **Disclaimer:** NVGhidra is not an official NVIDIA project. It is not affiliated with, endorsed by, or supported by NVIDIA Corporation. NVIDIA and CUDA are trademarks of NVIDIA Corporation. The encodings it uses were recovered independently from disassembler output. No NVIDIA documentation, source or binaries are included.

## Overview

A Ghidra extension that disassembles NVIDIA SASS for `sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100` and `sm_120`. The extension is made up of three parts:

- **Cubin loader.** Extracts every cubin out of a standalone cubin, a fatbin, or a host binary (ELF, `.so`, `.exe`, `.dll`) and loads each as its own program. Compressed fatbins (Zstandard and NVIDIA LZ77) are handled without the CUDA toolkit.
- **SLEIGH languages.** One variant per architecture, `NVIDIA_SASS:LE:128:sm_XX`, generated from the recovered encoding tables in `tables/<sm>/`.
- **Host-device analyzers.** Link each host launch stub to its device kernel and name kernel parameters with their host-side types.

It is a disassembler only. Instructions decode and print but are not lifted to p-code, except `BRA` branches, which give the listing control-flow edges. Instructions the pipeline never recovered show as `UNK`.

## Installation

Needs Ghidra 12.x and a JDK. The CUDA toolkit is not required.

```bash
export GHIDRA_INSTALL_DIR=/path/to/ghidra_12.1.2_PUBLIC
bash tools/build.sh                       # zip lands in dist/
SM="sm_90 sm_120" bash tools/build.sh     # only these architectures
```

In Ghidra, open **File > Install Extensions**, add the zip from `dist/`, make sure it is checked, and restart.

## Usage

### Importing a CUDA binary

Import the file and pick the **CUDA Cubin (NVIDIA SASS)** loader. The language list shows one variant per architecture. Each cubin of that architecture becomes its own program, with a function at every kernel entry. A file holding one cubin keeps its name, and a file holding several gives programs named `<file>.sm<NNN>.<i>.cubin`. Import again to view another architecture. Only the first 64 MiB of a host binary's fatbin section is read, so very large libraries may load only some of their cubins.

Headless:

```bash
$GHIDRA_INSTALL_DIR/support/analyzeHeadless <proj_dir> <proj> \
    -import mylib.so -loader CubinLoader -processor NVIDIA_SASS:LE:128:sm_90
```

Without `-processor` the newest architecture in the file is used. Headless analysis only runs on the first program an import creates, so analyze the rest afterwards to get branch edges.

```bash
$GHIDRA_INSTALL_DIR/support/analyzeHeadless <proj_dir> <proj> -process
```

### Cross-device references

Import the same file twice into one project, cubins first, then the host program with analysis on. The analyzer can only link device programs that are already in the project.

```bash
$GHIDRA_INSTALL_DIR/support/analyzeHeadless <proj_dir> <proj> \
    -import ./myapp -loader CubinLoader -noanalysis
$GHIDRA_INSTALL_DIR/support/analyzeHeadless <proj_dir> <proj> \
    -import ./myapp -loader ElfLoader
```

This adds the following:

- **Launch links.** Each `__cudaRegisterFunction` call site gets an external reference into the kernel's SASS. Stubs and kernels get comments naming each other and a `CUDA` bookmark, so filtering bookmarks by `CUDA` lists the whole mapping.
- **Kernel parameters.** Constant-bank reads such as `c[0x0][0x380]` become references to labels named `<kernel>_param_N`, with types taken from the mangled kernel name. `extern "C"` kernels keep offsets and sizes but no types.

## License

Copyright 2026 Mitchell Petingola. Licensed under the [Apache License, Version 2.0](LICENSE.txt). Part of the [nvidia-instruction-recovery](../README.md) project. Bundles [aircompressor](https://github.com/airlift/aircompressor) 0.27 (Apache-2.0).
