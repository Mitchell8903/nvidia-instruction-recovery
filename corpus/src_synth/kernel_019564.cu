// task: Solve 6x6 linear system for LM update (float, inverse of approximated Hessian).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - float[36], b - float[6]
// bounds: A is a valid 6x6 matrix; b is a valid 6-element vector
// launch: gridDim.x * blockDim.x >= 1

__device__ void solveLinearSystem(float* A, float* b) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 36) return;

    // Initialize shared memory for sub-matrix and vector
    __shared__ float sA[36];
    __shared__ float sb[6];

    sA[idx] = A[idx];
    if (threadIdx.x < 6) {
        sb[threadIdx.x] = b[threadIdx.x];
    }
    __syncthreads();

    // Solve the linear system using Gaussian elimination
    for (int i = 0; i < 5; ++i) {
        float pivot = sA[i * 6 + i];
        if (pivot == 0.0f) return;

        for (int j = i + 1; j < 6; ++j) {
            float factor = sA[j * 6 + i] / pivot;
            for (int k = i; k < 6; ++k) {
                // WAW race introduced here
                sA[j * 6 + k] -= factor * sA[i * 6 + k];
            }
        }

        // WAW race introduced here
        sb[i] /= pivot;
    }

    // Back-substitution
    for (int i = 5; i >= 0; --i) {
        float sum = 0.0f;
        for (int j = i + 1; j < 6; ++j) {
            sum += sA[i * 6 + j] * sb[j];
        }
        // WAW race introduced here
        sb[i] -= sum / sA[i * 6 + i];
    }

    // Write the result back to global memory
    if (idx < 36) A[idx] = sb[idx % 6];
}

extern "C" __global__ void kernel_entry(float* A, float* b) {
    solveLinearSystem(A, b);
}
