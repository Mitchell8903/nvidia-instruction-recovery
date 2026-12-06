// task: FEM 2D inverse matrix calculation for element preconditioning (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix, size: n x n, strideA: leading dimension of A
// bounds: n > 0, strideA >= n
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* A, int n, int strideA) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Out-of-bounds read introduced here
        float a0 = A[i + 0 * strideA];
        float a1 = A[i + 1 * strideA];
        float det = a0 * a1 - a1 * a0; // Assuming the matrix is 2x2 for simplicity
        if (det != 0.0f) {
            float inv_det = 1.0f / det;
            A[i + 0 * strideA] = a1 * inv_det;
            A[i + 1 * strideA] = -a0 * inv_det;
        }
    }
}
