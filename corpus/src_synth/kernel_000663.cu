// task: Sparse matrix-vector product for symmetric banded matrix (DIA, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector (float*), y - output vector (float*), A - diagonal elements of the sparse matrix (float*), stride - stride between consecutive elements in A (int), n - size of the vectors (int)
// bounds: n > 0, stride >= n
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x <= n

extern "C" __global__ void kernel_entry(float* x, float* y, const float* A, int stride, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int diag_idx = idx + i;
        if (diag_idx >= 0 && diag_idx < n) {
            sum += A[diag_idx * stride] * x[idx];
        }
    }

    y[idx] = sum;
}
