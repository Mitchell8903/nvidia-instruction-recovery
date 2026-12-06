// task: Gain matrix G formation (G = H^T * W * H, double, sparse matrix multiplication)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   H - input matrix in row-major order, size m x n, double
//         W - input matrix in column-major order, size n x p, double
//         G - output matrix, size m x p, double (sparse)
// bounds: m > 0, n > 0, p > 0
// launch: (m * p) / (32 * 32), threads = (32, 32)

__device__ __forceinline__ double safeAccess(double* mat, long long row, long long col, long long rows, long long cols) {
    return (row >= 0 && row < rows && col >= 0 && col < cols) ? mat[row * cols + col] : 0.0;
}

extern "C" __global__ void kernel_entry(double* H, double* W, double* G, int m, int n, int p) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= p) return;

    double sum = 0.0;
    for (long long k = 0; k < n; ++k) {
        sum += safeAccess(H, row, k, m, n) * safeAccess(W, k, col, n, p);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    G[row * p + col] = sum;
}
