// task: Newton's method for system of 2 float equations, using an LU decomposition for the Jacobian
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *x - input/output vector, float *A - matrix A, float *b - vector b
// bounds: x, A, b are properly allocated and initialized on device, grid size is large enough to cover all elements of x
// launch: 1 block with blockDim.x = number of equations

__device__ void luDecomposition(float* A, int n) {
    for (int k = 0; k < n; ++k) {
        if (A[k * n + k] == 0.0f) {
            // Handle zero pivot
            return;
        }
        for (int j = k + 1; j < n; ++j) {
            A[j * n + k] /= A[k * n + k];
        }
        for (int i = k + 1; i < n; ++i) {
            for (int j = k + 1; j < n; ++j) {
                A[i * n + j] -= A[i * n + k] * A[k * n + j]; // Non-atomic write
            }
        }
    }
}

__device__ void solveLu(float* L, float* U, float* b, int n, float* x) {
    // Solve Ly = b
    for (int i = 0; i < n; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < i; ++j) {
            sum += L[i * n + j] * x[j];
        }
        x[i] = b[i] - sum;
    }

    // Solve Ux = y
    for (int i = n - 1; i >= 0; --i) {
        float sum = 0.0f;
        for (int j = i + 1; j < n; ++j) {
            sum += U[i * n + j] * x[j];
        }
        x[i] = (x[i] - sum) / U[i * n + i];
    }
}

extern "C" __global__ void kernel_entry(float* x, float* A, float* b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    int n = blockDim.x; // Number of equations

    luDecomposition(A, n);
    solveLu(A, A, b, n, x);

    __syncthreads();
}
