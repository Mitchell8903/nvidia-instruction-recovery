// task: Initialize float population with values clamped to a specific range.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pop: pointer to float population, N: size of population, minVal: lower bound, maxVal: upper bound
// bounds: N > 0, pop points to a valid array of N floats
// launch: 1D grid with at least N threads

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* pop, int N, float minVal, float maxVal) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    
    pop[idx] = clamp(pop[idx], minVal, maxVal);
}
