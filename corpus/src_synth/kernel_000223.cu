// task: Apply Householder reflector to a matrix (A = (I-tau*v*v^T)*A) float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dot_product(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* A, float* v, float tau, int m, int n, int lda) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        float dot = 0.0f;
        for (int j = 0; j < n; ++j) {
            dot += A[row * lda + j] * v[j];
        }
        float* a_row = &A[row * lda];
        for (int j = 0; j <= n; ++j) { // Out-of-bounds write here
            a_row[j] -= tau * dot * v[j]; // Shifted by +1
        }
    }
}
