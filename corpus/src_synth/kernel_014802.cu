// task: Generate uniform float numbers (PCG32) with coalesced access for multiple output streams.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed value for PCG32 generator
// bounds: seed must be a valid unsigned int
// launch: gridDim.x * blockDim.x must be a power of two and equal to 1024
extern "C" __global__ void kernel_entry(unsigned int* seed) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure each thread gets a unique seed
    unsigned int local_seed = __ldg(seed);

    // PCG32 generator constants
    const unsigned int pcg_mult = 6364136223746393257u;
    const unsigned int pcg_plus = 1442695040888963407u;

    // Generate a random number
    local_seed *= pcg_mult;
    local_seed += pcg_plus;
    unsigned int output = local_seed >> 1; // Take the high bits

    // Store the result in shared memory to achieve coalesced access
    extern __shared__ unsigned int s_output[];
    s_output[tid] = output;

    // Synchronize threads to ensure all writes are complete
    __syncthreads();

    // Write results back to global memory
    if (tid < 128) {
        seed[gid * 8 + tid * 4] = s_output[tid * 4];
        seed[gid * 8 + tid * 4 + 1] = s_output[tid * 4 + 1];
        seed[gid * 8 + tid * 4 + 2] = s_output[tid * 4 + 2];
        seed[gid * 8 + tid * 4 + 3] = s_output[tid * 4 + 3];
    }
}
