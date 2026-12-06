// task: Floyd-Warshall using `__syncthreads()` for row/col synchronization (float distances)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dist, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row >= n || col >= n) return;

    // Initialize shared memory for the row and column
    __shared__ float s_dist[256];
    s_dist[threadIdx.y] = dist[row * n + col];

    // Floyd-Warshall algorithm using shared memory
    int k;
    for (k = 0; k < n; ++k) {
        if (k == row || k == col) continue;

        // Bounds check for shared memory access
        if (threadIdx.y >= n || k >= n) continue;

        float dist_k_col = s_dist[threadIdx.y];
        float dist_row_k = dist[row * n + k];

        // Update the distance in shared memory
        if (dist[row * n + col] > dist_k_col + dist_row_k) {
            s_dist[threadIdx.y] = dist_k_col + dist_row_k;
        }
    }

    // Write back to global memory without synchronization
    dist[row * n + col] = s_dist[threadIdx.y];
}
