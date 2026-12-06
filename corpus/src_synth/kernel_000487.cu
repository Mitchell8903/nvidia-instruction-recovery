// task: Triangular matrix inverse element (inv(A)[i][j]) float, for a single block
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* invA, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || j >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += A[i * n + k] * invA[k * n + j];
    }
    invA[i * n + j + 1] = sum; // Out-of-bounds write
}
