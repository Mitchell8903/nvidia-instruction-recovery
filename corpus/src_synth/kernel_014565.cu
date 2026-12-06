// task: Generate uniform float numbers (ChaCha8) per thread to global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed value for ChaCha8
// bounds: none, launch contract is (1, 1, 1) with any block size
// launch: none

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed) {
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    output[tid] = seed;
}
