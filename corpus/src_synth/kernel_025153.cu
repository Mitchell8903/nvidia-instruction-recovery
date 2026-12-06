// task: Spectral: Build a sparse adjacency matrix from float k-NN graph
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   k: number of nearest neighbors per node
// bounds: k must be positive, grid and block sizes are powers of two
// launch: threads per block must divide k
extern "C" __global__ void kernel_entry(int* adjacency_matrix, float* distances, int num_nodes, int k) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node >= num_nodes) return;

    // Initialize shared memory
    __shared__ float shared_distances[256];
    __shared__ int shared_indices[256];

    // Load distances into shared memory
    const int idx = threadIdx.x * k + blockIdx.y % k;
    if (idx < k * num_nodes) {
        shared_distances[threadIdx.x] = distances[idx];
        shared_indices[threadIdx.x] = idx / k;
    }
    __syncthreads();

    // Build adjacency matrix for the current node
    int out_index = node * k;
    for (int i = 0; i < k; ++i) {
        if (threadIdx.x + i < k) {
            const float dist = shared_distances[threadIdx.x + i];
            const int neighbor_node = shared_indices[threadIdx.x + i];

            // Ensure valid indices
            if (dist > 0 && neighbor_node >= 0 && neighbor_node < num_nodes) {
                adjacency_matrix[out_index] = neighbor_node; // Vulnerability: non-atomic write
                out_index++;
            }
        }
    }
}
