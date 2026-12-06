// task: Floyd-Warshall iteration (double, adjacency matrix, tiled with shared memory).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_adj: input adjacency matrix, n: size of the matrix
// bounds: n must be a multiple of TILE_SIZE
// launch: gridDim.x = gridDim.y = (n + TILE_SIZE - 1) / TILE_SIZE, blockDim.x = blockDim.y = TILE_SIZE

extern "C" __global__ void kernel_entry(double* d_adj, int n) {
    const int TILE_SIZE = 16;
    __shared__ double s_adj[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    long long row = by * TILE_SIZE + ty;
    long long col = bx * TILE_SIZE + tx;

    // Initialize shared memory with values from global memory
    if (row < n && col < n) {
        s_adj[ty][tx] = d_adj[row * n + col];
    } else {
        s_adj[ty][tx] = (double)1e308; // Use a large number to represent infinity
    }

    for (int k = 0; k < n; k++) {
        long long k_idx = k * n;

        // Load diagonal elements
        double k_row_k_col = s_adj[ty][k % TILE_SIZE];
        double k_col_k_row = s_adj[k % TILE_SIZE][tx];

        if (row < n && col < n) {
            // Update the distance matrix using Floyd-Warshall formula
            if (s_adj[ty][tx] > k_row_k_col + k_col_k_row) {
                s_adj[ty][tx] = k_row_k_col + k_col_k_row;
            }
        }

    }

    __syncthreads();

    // Write back the results to global memory
    if (row < n && col < n) {
        d_adj[row * n + col] = s_adj[ty][tx];
    }
}
