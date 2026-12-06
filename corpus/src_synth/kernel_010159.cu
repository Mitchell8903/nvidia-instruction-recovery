// task: Precompute Cholesky decomposition (double) for a small covariance matrix, storing in shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mat - input covariance matrix; out - output Cholesky matrix
// bounds: mat is square and symmetric; out has same dimensions as mat
// launch: at least one block with enough shared memory to fit the matrix

extern "C" __global__ void kernel_entry(double* mat, double* out) {
    const int N = blockDim.x;
    extern __shared__ double sdata[];

    for (int i = 0; i < N; ++i) {
        sdata[threadIdx.x * N + threadIdx.y] = mat[threadIdx.x * N + threadIdx.y];
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        if (threadIdx.x == k) {
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                sum += sdata[j * N + k] * sdata[j * N + k];
            }
            sdata[k * N + k] = sqrt(sdata[k * N + k] - sum);
        } else if (threadIdx.x > k && threadIdx.x <= threadIdx.y) {
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                sum += sdata[j * N + threadIdx.x] * sdata[j * N + k];
            }
            sdata[threadIdx.x * N + threadIdx.y] = (sdata[threadIdx.x * N + threadIdx.y] - sum) / sdata[k * N + k];
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < N/2) { __syncthreads(); }

    for (int i = 0; i < N; ++i) {
        out[threadIdx.x * N + threadIdx.y] = sdata[i * N + threadIdx.y];
    }
}
