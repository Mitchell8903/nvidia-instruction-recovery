// task: FEM solve small dense system via Cholesky (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix, b: input vector, x: output vector
// bounds: A is n x n, b and x are length n, n <= 1024
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A, float* b, float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Forward elimination
    for (int k = 0; k < idx; ++k) {
        __syncthreads();
        float A_kk = A[idx * n + k];
        A[idx * n + k] = 0.0f;
        for (int j = k + 1; j <= idx; ++j) { // <-- Shifted read index by +1
            A[idx * n + j] -= A[k * n + j] * A_kk / A[k * n + k];
        }
    }

    // Back substitution
    float x_idx = b[idx];
    for (int k = idx - 1; k >= 0; --k) {
        x_idx -= A[idx * n + k] * x[k];
        __syncthreads();
        A[idx * n + k] = 0.0f;
    }
    x[idx] = x_idx / A[idx * n + idx];
}
