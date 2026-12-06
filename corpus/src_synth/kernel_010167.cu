// task: Initialize an array of RNG states (unsigned long long) for PCG64 using thread indices.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out: pointer to output array, seed: initial seed for all threads
// bounds: launch with gridDim.x * blockDim.x > 0
// launch: 1D launch with gridDim.x * blockDim.x threads
extern "C" __global__ void kernel_entry(unsigned long long* out, unsigned long long seed) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // PCG64 constants
    static constexpr unsigned long long MUL = 63641362237463957L;
    static constexpr unsigned long long INC = 1442695040888963407L;

    // Initialize state with thread index and seed
    out[idx + 1] = seed * MUL + idx + INC; // OOB write here
}
