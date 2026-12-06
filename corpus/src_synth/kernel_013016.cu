// task: Vector cos approximation for float (C[i]=__cosf(A[i]))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input array of floats, C: output array of floats
// bounds: A and C must be allocated with at least 'n' elements each
// launch: n must be a multiple of blockDim.x

__device__ float cos_approx(float x) {
    // Simple Pade approximation for cosine
    const float half = 0.5f;
    const float one_third = 1.0f / 3.0f;
    const float five_twelve = 5.0f / 12.0f;
    return 1.0f - x * x * (half - one_third * x * x);
}

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    C[idx] = cos_approx(A[idx]);
}
