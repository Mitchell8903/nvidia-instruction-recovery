// task: Floyd-Warshall iteration (float, adjacency matrix, L2 cache hints).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adj_matrix - input adjacency matrix, n - size of the matrix, d - destination for distance matrix
// bounds: n > 0, adj_matrix and d are properly allocated
// launch: min blockDim.x = 16, max blockDim.x = 256, gridDim.x = (n + blockDim.x - 1) / blockDim.x

__device__ float l2_norm(float a, float b) {
    return sqrtf(a * a + b * b);
}

extern "C" __global__ void kernel_entry(const float* adj_matrix, float* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int k = 0; k < n; ++k) {
        __syncthreads();
        float dist_i_k = adj_matrix[i * n + k];
        if (dist_i_k == -1.0f) continue; // Assume -1 indicates infinity

        for (int j = 0; j < n; ++j) {
            __syncthreads();
            float dist_k_j = adj_matrix[k * n + j];
            if (dist_k_j == -1.0f) continue;

            d[i * n + j] = l2_norm(dist_i_k, dist_k_j);
        }
    }
}
