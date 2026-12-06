// task: Evaporate half pheromone trails on an adjacency matrix
// injection_type: safe

#include <cuda_runtime.h>

// args:   adj_matrix - input/output adjacency matrix of size n*n
// bounds: n > 0, adj_matrix is accessible in global memory with bounds [0, n-1][0, n-1]
// launch: gridDim.x * blockDim.x >= n

__device__ float evaporate(float pheromone) {
    return pheromone * 0.5f;
}

extern "C" __global__ void kernel_entry(float* adj_matrix, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) {
        return;
    }
    const int row = static_cast<int>(idx / n);
    const int col = static_cast<int>(idx % n);

    // Bounds check
    if (row < 0 || row >= n || col < 0 || col >= n) {
        return;
    }

    __shared__ float shared_adj_matrix[16][16];
    const int s_row = threadIdx.x / 4;
    const int s_col = threadIdx.y / 4;

    // Load data into shared memory
    if (row < n && col < n) {
        shared_adj_matrix[s_row][s_col] = adj_matrix[row * n + col];
    }
    __syncthreads();

    // Evaporate pheromone in shared memory
    if (s_row < 4 && s_col < 4) {
        shared_adj_matrix[s_row][s_col] = evaporate(shared_adj_matrix[s_row][s_col]);
    }

    // Write back to global memory
    if (row < n && col < n) {
        adj_matrix[row * n + col] = shared_adj_matrix[s_row][s_col];
    }
}
