// task: Perform fused fitness evaluation and constraint penalty calculation for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input values, y - target values, w - weights, p - penalties
// bounds: grid size must be at least 1, block size must be at least 1
// launch: each thread calculates one element of the output array

__device__ float fused_fitness(const float& x, const float& y, const float& w, const float& p) {
    return fminf(fabsf(x - y), 1.0f) * w + p;
}

extern "C" __global__ void kernel_entry(float* output, const float* x, const float* y, const float* w, const float* p, int size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < size) {
        // WAW data race vulnerability: replace atomicAdd with a non-atomic write
        output[tid] = fused_fitness(x[tid], y[tid], w[tid], p[tid]);
    }
}
