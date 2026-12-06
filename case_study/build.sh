#!/usr/bin/env bash
# Build every security testcase under testcases/ into a host binary that embeds a
# device cubin for the target architecture, using stock nvcc (no custom toolchain).
#
# We deliberately use nvcc/ptxas rather than CUSAFE's original clang-CUDA + LLVM-pass
# pipeline: (1) it needs only the CUDA toolkit, and (2) it produces the same
# nvcc/ptxas SASS dialect the recovered tables were derived from, so the embedded
# cubins line up with the Ghidra extension.
#
# Usage: ./build.sh [sm_arch]   (default sm_120)
set -uo pipefail

ARCH="${1:-sm_120}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TC="$HERE/testcases"

command -v nvcc >/dev/null || { echo "nvcc not found (need the CUDA toolkit)"; exit 1; }
echo "toolkit: $(nvcc --version | sed -n 's/.*release /release /p')"
echo "target : $ARCH"
echo "---"

built=0; nokernel=0; failed=0
for dir in "$TC"/*/; do
  name="$(basename "$dir")"
  src="$(ls "$dir"/*.cu 2>/dev/null | head -1)"
  [ -n "$src" ] || { echo "SKIP $name (no .cu source)"; continue; }
  out="$dir/$name"                     # host ELF, named after the testcase
  if ! nvcc -arch="$ARCH" -o "$out" "$src" >"$dir/build.log" 2>&1; then
    echo "FAIL $name  (see testcases/$name/build.log)"; failed=$((failed+1)); continue
  fi
  # Count DEVICE KERNELS, not embedded cubins. nvcc links the CUDA runtime into
  # every binary and that alone embeds cubins for the target arch -- a testcase
  # with no __global__ function still gets two, both holding zero kernels. So
  # "has a cubin" would report device code where there is none; one .text.<kernel>
  # section per kernel is what actually matches the manifest's has_device_code.
  kernels="$(cuobjdump -elf "$out" 2>/dev/null | grep -cE '^\.text\.')"
  if [ "$kernels" -gt 0 ]; then
    echo "OK   $name  ($kernels kernel(s) for $ARCH)"; built=$((built+1))
  else
    echo "OK   $name  (no device kernel; host-only testcase)"; nokernel=$((nokernel+1))
  fi
done
echo "---"
echo "with device kernels: $built   host-only (no kernel): $nokernel   failed: $failed"
[ "$failed" -eq 0 ]
