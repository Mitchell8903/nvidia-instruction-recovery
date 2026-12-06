// task: Max flow min cut using adjacency matrix (float flow)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adj_matrix: float* - Pointer to the adjacency matrix of the graph
// bounds: adj_matrix is a square matrix of size n x n where n <= 1024
// launch: gridDim.x = gridDim.y = ceil(n / blockDim.x)
extern "C" __global__ void kernel_entry(float* adj_matrix, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    // Initialize the flow for each edge
    float max_flow = 0.0f;
    for (int col = 0; col < n; ++col) {
        if (col == row) continue;
        max_flow += adj_matrix[row * n + col];
    }

    // Store the maximum flow in the first column of the adjacency matrix
    __syncthreads();
    // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write to the same address
    adj_matrix[row * n] = max_flow;
}
