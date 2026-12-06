// task: Block diagonal matrix-vector multiply float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float block_diag_multiply(float val) {
    return val * val;
}

extern "C" __global__ void kernel_entry(
    const float* A, // Input matrix A
    float* B,       // Output vector B
    int m,          // Number of rows in A and length of B
    int n           // Number of columns in A (and hence elements in each block)
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += block_diag_multiply(A[idx * n + j]);
    }
    // Removed __syncthreads()
    B[idx] = sum; // Race condition here
}
