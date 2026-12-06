// task: Spectral: Compute the non-diagonal elements of the Laplacian matrix (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, N - size of matrix
// bounds: N > 0, A is a valid pointer to an NxN matrix
// launch: gridDim.x * blockDim.x >= N

__device__ float laplacian_element(float* A, int i, int j, int N) {
    if (i == j) return 0.0f; // Non-diagonal elements only
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[i * N + k] * A[j * N + k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        int i = idx / N;
        int j = idx % N;
        if (i != j) {
            result[idx] = laplacian_element(A, i, j, N);
        } else {
            result[idx] = 0.0f; // Diagonal elements are set to 0
        }
    }
}
