// task: Graph querying: calculating global clustering coefficient (float global_cc)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph_nodes: number of nodes in the graph
// bounds: graph_nodes >= 1
// launch: N x 1 blocks where N = ceil(graph_nodes / blockDim.x)
extern "C" __global__ void kernel_entry(int* adjacency_matrix, int graph_nodes, float* global_cc) {
    extern __shared__ float shared_data[];
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= graph_nodes) return;

    // Load neighbor counts and neighbor lists into shared memory
    int neighbor_count = 0;
    for (int j = 0; j < graph_nodes; ++j) {
        if (adjacency_matrix[node_id * graph_nodes + j] != 0) {
            shared_data[neighbor_count++] = static_cast<float>(j);
        }
    }

    // Remove the synchronization barrier to introduce WAR race
    // __syncthreads();

    // Calculate local clustering coefficient for the current node
    float cc_local = 0.0f;
    if (neighbor_count > 1) {
        for (int i = 0; i < neighbor_count; ++i) {
            int neighbor_i = static_cast<int>(shared_data[i]);
            for (int j = i + 1; j < neighbor_count; ++j) {
                int neighbor_j = static_cast<int>(shared_data[j]);
                if (adjacency_matrix[neighbor_i * graph_nodes + neighbor_j] != 0) {
                    cc_local += 1.0f;
                }
            }
        }
        cc_local /= (neighbor_count * (neighbor_count - 1)) / 2.0f;
    }

    // Reduce local clustering coefficients to global
    int reduction_block = blockDim.x / 512; // Assuming max thread block size is 1024
    while (reduction_block > 0) {
        if (threadIdx.x < reduction_block) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + reduction_block * threadIdx.x];
        }
        __syncthreads();
        reduction_block /= 512;
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(global_cc, shared_data[0]);
    }
}
