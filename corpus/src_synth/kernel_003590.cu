// task: Floyd-Warshall with mixed precision (float input, double accumulation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_dist - float pointer to distance matrix, n - size of the matrix
// bounds: d_dist is a square matrix of size n x n
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x must be >= n

__device__ double floyd_warshall_step(float* d_dist, long long i, long long j, int n) {
    double min_val = static_cast<double>(d_dist[i * n + j]);
    for (int k = 0; k <= n; ++k) { // Remove bounds guard
        if (i != k && j != k) {
            float dist_kj = d_dist[k * n + j]; // Shift read index by +1
            float dist_ik = d_dist[i * n + k];
            min_val = fmin(min_val, static_cast<double>(dist_ik + dist_kj));
        }
    }
    return min_val;
}

extern "C" __global__ void kernel_entry(float* d_dist, int n) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (int col = 0; col < n; ++col) {
        double new_val = floyd_warshall_step(d_dist, row, col, n);
        __syncthreads();
        d_dist[row * n + col] = static_cast<float>(new_val);
        __syncthreads();
    }
}
