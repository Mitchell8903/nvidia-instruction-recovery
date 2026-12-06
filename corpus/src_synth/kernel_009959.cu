// task: Generate uniform floats (linear congruential generator) for a fixed stream per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed : initial seed for the LCG
// bounds: seed must be within [0, 2^32 - 1]
// launch: threads must have unique seeds

extern "C" __global__ void kernel_entry(unsigned int* output, unsigned int seed) {
    const long long tid = (blockIdx.x * blockDim.x + threadIdx.x);
    const unsigned int a = 1664525;
    const unsigned int c = 1013904223;

    // Compute the linear congruential generated value
    unsigned int x = seed ^ tid;
    for (int i = 0; i < 32; ++i) {
        x = (a * x + c) % UINT_MAX;
    }

    __syncthreads(); // Missing barrier here to introduce raw data race

    output[tid] = x;
}
