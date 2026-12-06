// task: Generate uniform float numbers (PCG32) per thread to global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed for PCG32 generator, out: pointer to output array
// bounds: grid/block size can vary; out must be large enough to hold all threads' results
// launch: num_blocks * blockDim.x == total threads

extern "C" __global__ void kernel_entry(unsigned long long seed, float* out) {
    // Initialize local state for PCG32 generator
    unsigned long long state = seed + blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int result;

    // Compute random number using PCG32 algorithm
    result = (state * 6364136223859793237ULL) >> 17; // low 32 bits of state * multiplier
    state += 1442695040888963407ULL; // increment

    // Store result in global memory
    out[threadIdx.x] = (float)result / 4294967295.0f; // Normalize to [0, 1)
}
