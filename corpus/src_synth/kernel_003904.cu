// task: Graph deserialization from a specific format (int graph_data)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph_data - pointer to serialized graph data in int format
// bounds: graph_data is valid for at least num_nodes * (num_nodes + 1) / 2 * sizeof(int)
// launch: grid-stride loop over nodes, block size depends on max_num_nodes

__device__ __forceinline__ void load_graph_data(const int* __restrict__ graph_data, const int node_id, int& out_degree, int* __restrict__ out_neighbors, int* __restrict__ out_weights) {
    int index = node_id * (node_id + 1) / 2;
    for (int i = 0; i <= node_id; ++i) { // Change "<" to "<="
        if (graph_data[index + i] == -1) break;
        out_degree++;
        out_neighbors[out_degree - 1] = graph_data[index + i];
        out_weights[out_degree - 1] = graph_data[index + i + node_id]; // No change
    }
}

extern "C" __global__ void kernel_entry(const int* __restrict__ graph_data, int num_nodes, int* __restrict__ degrees, int* __restrict__ neighbors, int* __restrict__ weights) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    int out_degree = 0;
    load_graph_data(graph_data, node_id, out_degree, neighbors + node_id * num_nodes, weights + node_id * num_nodes);
    degrees[node_id] = out_degree;
}
