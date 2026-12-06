// task: Binomial tree backward induction using shared memory for current and next level (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* current, float* next, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load values from global memory to shared memory
    extern __shared__ float s_current[];
    extern __shared__ float s_next[];

    s_current[threadIdx.x] = current[idx];
    s_next[threadIdx.x] = next[idx];

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Perform backward induction using shared memory
    if (idx > 0 && idx < n - 1) {
        s_next[threadIdx.x] = (s_next[threadIdx.x - 1] + s_next[threadIdx.x + 1]) * 0.5f;
    }

    __syncthreads();

    // Write results back to global memory
    next[idx] = s_next[threadIdx.x];
}
