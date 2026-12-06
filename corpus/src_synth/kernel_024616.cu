// task: Perform Householder QR decomposition step for float matrix.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *tau, int m, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= m || j >= n) return;

    __shared__ float v[256];
    float h = 0.0f;

    // Compute the vector v and the scalar h
    for (int k = 0; k < m && k <= i; ++k) {
        h += A[i * n + k] * A[i * n + k];
    }
    __syncthreads();

    if (i == j) {
        h = -sqrtf(h);
    } else if (j > i) {
        h = 0.0f;
    }

    // Compute the vector v
    for (int k = 0; k < m && k <= i; ++k) {
        if (i == j) {
            A[i * n + k] -= h * A[i * n + k]; // Out-of-bounds write here
        } else if (j > i) {
            A[j * n + k] += A[i * n + k] / h;
        }
    }
    __syncthreads();

    // Compute tau
    if (i == 0) {
        tau[j] = h;
    }

    // Apply the transformation to the rest of the matrix
    for (int k = i + 1; k < m && k <= i; ++k) {
        A[i * n + k] /= h;
    }
    __syncthreads();

    if (j > i) {
        float s = 0.0f;
        for (int k = i + 1; k < m && k <= i; ++k) {
            s += A[j * n + k];
        }
        s /= h;
        for (int k = i + 1; k < m && k <= i; ++k) {
            A[j * n + k] -= s * A[i * n + k];
        }
    }

    __syncthreads();
}
