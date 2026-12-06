// task: Apply a specific crossover operator to float individuals using shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float rand_float(unsigned long long *seed) {
    *seed = (*seed * 636413622385279323ULL) + 1442695040888963407ULL;
    return (*seed >> 27) / (float)(1LL << 27);
}

extern "C" __global__ void kernel_entry(float *i1, float *i2, float *o, int n, unsigned long long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float r = rand_float(&seed);
    o[idx] = r < 0.5f ? i1[idx] : i2[idx + 1]; // OOB READ HERE
}
