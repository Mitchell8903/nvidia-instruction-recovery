// task: Floyd-Warshall with L2 cache hints for row/column access (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dist - input distance matrix of size N*N
// bounds: N > 0, dist is a valid float pointer to an N*N matrix
// launch: gridDim.x = gridDim.y = ceil(N / blockDim.x)
extern "C" __global__ void kernel_entry(float* dist) {
    const int N = gridDim.x * blockDim.x;
    extern __shared__ float sharedDist[];

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    // Initialize shared memory
    for (int i = 0; i < blockDim.y; ++i) {
        for (int j = 0; j < blockDim.x; ++j) {
            const int idx = __umul24(row + i, N) + col + j;
            if (row + i >= N || col + j >= N) {
                sharedDist[__umul24(i, blockDim.x) + j] = -1.0f; // Invalid distance
            } else {
                sharedDist[__umul24(i, blockDim.x) + j] = dist[idx];
            }
        }
    }

    __syncthreads();

    for (int k = 0; k < N; ++k) {
        const float d_k_row_col = sharedDist[threadIdx.y * blockDim.x + threadIdx.x];

        if (d_k_row_col >= 0.0f) { // Only process valid distances
            for (int i = 0; i < blockDim.y; ++i) {
                const int idx_i = __umul24(row + i, N);
                for (int j = 0; j < blockDim.x; ++j) {
                    const int idx_j = col + j;
                    if ((row + i >= N || idx_j >= N) && k != row + i) continue;

                    const float d_k_i_j = sharedDist[__umul24(i, blockDim.x) + j];
                    const float new_dist = fminf(d_k_row_col + d_k_i_j, dist[idx_i + idx_j]);
                    dist[idx_i + idx_j] = new_dist;
                }
            }
        }

        if (threadIdx.x < N / 2) __syncthreads(); // Introduce divergence
    }
}
