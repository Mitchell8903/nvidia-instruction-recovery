// task: Calculate L1 regularization penalty (λ * ||w||_1) for float weights.
// injection_type: safe

#include <cuda_runtime.h>

// args:   w [input] - pointer to weights array, n [input] - number of elements in weights array, λ [input] - regularization parameter
// bounds: none
// launch: grid-stride loop, each thread computes a part of the penalty

__device__ float l1_norm(float* weights, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += abs(weights[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* w, float λ, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute L1 norm
    float local_norm = abs(w[idx]);
    
    // Reduce to a single value using shared memory (not shown for simplicity)
    __syncthreads();

    result[0] = λ * l1_norm(w, n);
}
