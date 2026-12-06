// task: Generate random numbers for jet fragmentation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, unsigned int seed, int size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(size)) return;

    // Initialize the random number generator state
    unsigned long long s[2];
    s[0] = seed + 2 * tid;
    s[1] = tid;

    // Generate a random number using a simple LCG
    for (int i = 0; i < 5; ++i) {
        s[0] = 1664525 * s[0] + 1013904223;
        s[1] = 1664525 * s[1] + 1013904223;
    }

    // Normalize to [0, 1)
    output[tid] = static_cast<float>(s[0]) / UINT_MAX;
}
