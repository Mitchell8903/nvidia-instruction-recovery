// task: Graph partitioning by randomized greedy approach (int partition IDs)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph_data - pointer to adjacency list data (int)
//         edge_weights - pointer to edge weights (float)
//         num_nodes - number of nodes in the graph (int)
//         partition_ids - output array for partition IDs (int)
// bounds: num_nodes > 0
// launch: min(1024, num_nodes), num_nodes
extern "C" __global__ void kernel_entry(const int* graph_data, const float* edge_weights, int num_nodes, int* partition_ids) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    // Initialize partition ID to 0 (arbitrary choice)
    partition_ids[node] = 0;

    // Simulate a randomized greedy approach for simplicity
    float max_gain = -1.0f;
    int best_partition = 0;

    // Assuming two partitions: 0 and 1
    for (int other_partition = 0; other_partition < 2; ++other_partition) {
        float gain = 0.0f;
        for (int neighbor = graph_data[node]; neighbor < graph_data[node + 1]; ++neighbor) {
            int edge_index = neighbor * num_nodes + node;
            if (edge_weights[edge_index] > 0) {
                // Simplified gain calculation
                gain += edge_weights[edge_index];
            }
        }

        if (gain > max_gain) {
            partition_ids[node] = other_partition;  // Race condition here: write before read
            max_gain = gain;
            best_partition = other_partition;
        }
    }

    partition_ids[node] = best_partition;
}
