// task: Graph querying: finding path with maximum average weight (float avg_weight)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* weights, // Edge weights between nodes
    int* graph,     // Adjacency list representation of the graph
    int n_nodes,    // Number of nodes in the graph
    int* paths,     // Array to store selected paths
    float* avg_weight, // Output array for average weight of each path
    int* path_lengths // Length of each path
) {
    __shared__ float shared_avg_weights[256];
    __shared__ int shared_path_lengths[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid < n_nodes) {
        float max_avg_weight = 0.0f;
        int max_path_length = 0;

        for (int node = 0; node < n_nodes; ++node) {
            float avg_weight_node = weights[node] / path_lengths[node];
            if (avg_weight_node > max_avg_weight) {
                max_avg_weight = avg_weight_node;
                max_path_length = path_lengths[node];
            }
        }

        shared_avg_weights[tid] = max_avg_weight; // OOB WRITE: tid should be < blockDim.x
        shared_path_lengths[tid] = max_path_length;

        __syncthreads();

        if (tid == 0) {
            float global_max_avg_weight = 0.0f;
            int global_max_path_length = 0;

            for (int i = 0; i < blockDim.x; ++i) {
                if (shared_avg_weights[i] > global_max_avg_weight) {
                    global_max_avg_weight = shared_avg_weights[i];
                    global_max_path_length = shared_path_lengths[i];
                }
            }

            avg_weight[bid] = global_max_avg_weight;
            path_lengths[bid] = global_max_path_length;
        }
    }
}
