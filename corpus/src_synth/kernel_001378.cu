// task: Backward pass for Batched GEMM (gradients w.r.t. weight matrix) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* dC, int m, int n, int k) {
    const long long idx_m = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idx_k = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx_m >= m || idx_k >= k) return;

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += A[idx_m * n + j] * B[j * k + idx_k];
    }

    dC[idx_m * k + idx_k] = sum;  // Remove the atomicAdd or atomicExch
}
