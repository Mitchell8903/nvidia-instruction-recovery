// task: Forward substitution for block lower triangular system (L*X=B) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* L, float* X, float* B, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) return;

    for (int k = 0; k < row; ++k) {
        if (threadIdx.x < k) { __syncthreads(); }
        float L_kj = L[row * n + k];
        float X_k = X[k * n + col];
        if (threadIdx.x < k) { __syncthreads(); }

        if (L_kj != 0.0f) {
            X[row * n + col] -= L_kj * X_k;
        }
    }

    __syncthreads();
}
