// task: Bidiagonalization step using Householder reflectors float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix (m x n), m - number of rows, n - number of columns
// bounds: m >= n, m > 0, n > 0
// launch: block size must be at least (n+1)
extern "C" __global__ void kernel_entry(float* A, int m, int n) {
    __shared__ float sH[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j;

    // Compute Householder reflector
    if (i < m) {
        float sum = 0.0f;
        for (j = 1; j <= n; ++j) {
            sum += A[i * m + j] * A[i * m + j];
        }
        __syncthreads();
        sH[threadIdx.x] = A[i * m + 1];
        if (threadIdx.x == 0) {
            float norm = sqrtf(sum);
            A[i * m + 1] -= norm;
            norm = sqrtf(A[i * m + 1] * A[i * m + 1]);
            if (norm != 0.0f) {
                A[i * m + 1] /= norm;
            }
        }
        __syncthreads();
        for (j = 1; j <= n; ++j) {
            A[i * m + j] *= sH[threadIdx.x];
        }
    }

    // Apply reflector to other rows
    if (i > 0 && i < m) {
        float sum = 0.0f;
        for (j = 1; j <= n; ++j) {
            sum += A[i * m + j] * sH[j];
        }
        __syncthreads();
        for (j = 1; j <= n; ++j) {
            A[i * m + j] -= sum * sH[j];
        }
    }

    // Apply reflector to other columns
    if (i < m && i > 0) {
        float sum = 0.0f;
        for (j = 1; j <= n; ++j) {
            sum += A[j * m + i] * sH[j];
        }
        __syncthreads();
        for (j = 1; j <= n; ++j) {
            A[j * m + i] -= sum * sH[j];
        }
    }
}
