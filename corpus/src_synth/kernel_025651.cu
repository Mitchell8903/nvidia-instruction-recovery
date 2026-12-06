// task: Calculate Kullback-Leibler divergence (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: pointer to float array representing probability distribution
//         q: pointer to float array representing probability distribution
//         n: number of elements in the distributions
// bounds: p and q are arrays of length n, n > 0
// launch: grid-stride loop over n elements

__device__ __forceinline__ float kl_divergence(float p, float q) {
    if (q == 0.0f || p <= 0.0f) return 0.0f; // Avoid log(0)
    return p * log2(p / q);
}

extern "C" __global__ void kernel_entry(float* p, float* q, float* result, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        float divergence = kl_divergence(p[idx], q[idx]);
        __syncthreads(); // Removed synchronization barrier
        atomicAdd(result, divergence);
    }
}
