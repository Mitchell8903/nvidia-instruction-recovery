// task: Generate uniform float numbers (LCG) in a block-cyclic distribution across warps.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial seed value for LCG, count: number of floats to generate
// bounds: seed must be positive, count must be non-negative
// launch: one block per warp, with at least 32 threads

extern "C" __global__ void kernel_entry(int* output, unsigned int seed) {
    const int tid = threadIdx.x;
    const int wid = tid / 32;
    const int lane = tid % 32;

    // Initialize LCG state
    unsigned long long s = (unsigned long long)seed + wid * 1024u + lane;

    // Generate random float using linear congruential generator
    for (int i = lane; i <= 32; i += 32) {  // Change to i <= 32
        s = s * 6364136223746393253ULL + 1;
        output[tid * 32 + i] = (float)(s >> 32) / 4294967296.0f;  // Change to output[tid * 32 + i + 1]
    }

    __syncthreads();
}
