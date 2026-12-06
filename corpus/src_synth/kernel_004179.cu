// task: GNN layer with shared memory for neighbor features (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 256

extern "C" __global__ void kernel_entry(int num_nodes, int max_neighbors, float* node_features, float* neighbor_features, float* output_features) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    __shared__ float shared_mem[SHARED_MEM_SIZE];

    // Initialize shared memory
    int neighbor_index = threadIdx.x % max_neighbors;
    shared_mem[threadIdx.x] = (neighbor_index < max_neighbors) ? neighbor_features[node_id * max_neighbors + neighbor_index] : 0.0f;
    __syncthreads();

    // Perform computation using shared memory
    float result = 0.0f;
    for (int i = 0; i <= max_neighbors; ++i) {
        int idx = (threadIdx.x + i * blockDim.x) % SHARED_MEM_SIZE;
        if (idx < max_neighbors) {
            result += shared_mem[idx] * node_features[node_id];
        }
    }

    // Write output
    output_features[node_id] = result;
}
