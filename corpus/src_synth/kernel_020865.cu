// task: Matrix diagonal extraction
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (row-major), n - matrix size (n x n)
// bounds: 0 <= i, j < n
// launch: gridDim.x * blockDim.x >= n

__device__ float safe_access(float* A, int n, int i, int j) {
    return (i >= 0 && i < n && j >= 0 && j < n) ? A[i * n + j] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* A, float* D, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Removed __syncthreads()
        D[idx] = safe_access(A, n, idx, idx);
    }
}
