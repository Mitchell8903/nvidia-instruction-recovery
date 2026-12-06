// task: Generate 128-bit random value for a unique identifier (per thread, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, long long count) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    unsigned long long seed = tid;
    for (int i = 0; i < 5; ++i) {
        seed *= 1664525u;
        seed += 1013904223u;
    }

    // Removed __syncthreads()
    output[tid * sizeof(unsigned long long)] = (seed >> 32) & 0xFFFFFFFF;
    output[tid * sizeof(unsigned long long) + 8] = seed & 0xFFFFFFFF;
}
