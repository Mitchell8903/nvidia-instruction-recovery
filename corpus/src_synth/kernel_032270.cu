// task: Calculate minimum cost flow (float, cost matrix updates, successive shortest path).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cost_matrix - float*, the cost matrix of the graph
// bounds: cost_matrix is at least n x n
// launch: gridDim.x == gridDim.y == (n + 7) / 8, blockDim.x == blockDim.y == 8
extern "C" __global__ void kernel_entry(float* cost_matrix, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n) {
        float min_cost = 0.0f;
        for (int k = 0; k <= n; ++k) { // Vulnerability: Change '<' to '<='
            if (cost_matrix[row * n + k] != 0.0f && cost_matrix[k * n + col] != 0.0f) {
                float current_cost = cost_matrix[row * n + k] + cost_matrix[k * n + col];
                if (current_cost < min_cost || min_cost == 0.0f) {
                    min_cost = current_cost;
                }
            }
        }
        cost_matrix[row * n + col] = min_cost;
    }
}
