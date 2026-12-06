// task: Compute inverse of 2x2 float matrices (batched)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    // args:   A - input batch of 2x2 matrices, B - output batch of inverted matrices, N - number of matrices in the batch
    // bounds: N > 0
    // launch: gridDim.x * blockDim.x >= N

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float a11 = A[idx * 4];
        float a12 = A[idx * 4 + 1];
        float a21 = A[idx * 4 + 2];
        float a22 = A[idx * 4 + 3];

        float det = a11 * a22 - a12 * a21;

        if (det != 0.0f) {
            B[idx * 4]     = a22 / det;
            B[idx * 4 + 1] = -a12 / det;
            B[idx * 4 + 2] = -a21 / det;
            B[idx * 4 + 3] = a11 / det;
        } else {
            // Handle the case when determinant is zero
            B[idx * 4]     = 0.0f;
            B[idx * 4 + 1] = 0.0f;
            B[idx * 4 + 2] = 0.0f;
            B[idx * 4 + 3] = 0.0f;
        }
    }
}
