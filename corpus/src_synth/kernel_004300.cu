// task: Graph analysis: community structure detection using modularity optimization (int labels)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* labels, 
    float* modularity, 
    const int* graph_edges, 
    const int* graph_edge_weights, 
    int num_nodes, 
    int num_edges) {

    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) {
        return;
    }

    float current_modularity = 0.0f;
    for (int i = 0; i < num_edges; ++i) {
        int edge_node1 = graph_edges[i];
        int edge_node2 = graph_edges[num_edges + i];
        float weight = graph_edge_weights[i];

        if (edge_node1 == node || edge_node2 == node) {
            continue;
        }

        int label1 = labels[edge_node1];
        int label2 = labels[edge_node2];

        if (label1 == label2) {
            current_modularity += weight / num_edges;
        }
    }

    __syncthreads(); // Missing synchronization barrier

    modularity[node] = current_modularity; // Race condition here
}
