// task: QR decomposition: Gram-Schmidt process for one column (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__device__ void subtractVectors(float* a, float* b, float* c, int n) {
    for (int i = 0; i < n; ++i) {
        a[i] -= c[i] * b[i];
    }
}

extern "C" __global__ void kernel_entry(float* A, float* Q, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n) return;

    // Compute the norm of the vector
    float norm = 0.0f;
    for (int i = 0; i < n; ++i) {
        norm += A[row * n + i] * A[row * n + i];
    }
    norm = sqrt(norm);

    // Normalize the vector
    Q[row * n + threadIdx.x] = A[row * n + threadIdx.x] / norm;  // WAW data race here

    __syncthreads();

    // Orthogonalize other vectors against this one
    for (int k = row + 1; k < n; ++k) {
        float coeff = dotProduct(Q, &A[k * n], n);
        subtractVectors(&Q[k * n], Q, &A[row * n], n);
    }
}
