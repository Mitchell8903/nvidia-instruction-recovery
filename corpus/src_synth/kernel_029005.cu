// task: Edge weighting for network graph (float, based on road speed limits)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph_edges: Pointer to array of edge data
//         graph_nodes: Pointer to array of node data
//         node_count: Number of nodes in the graph
//         edge_count: Number of edges in the graph
// bounds: graph_edges[i].from and graph_edges[i].to are valid indices into graph_nodes (0 <= from, to < node_count)
// launch: 1 block per node, each thread processes all edges connected to that node

struct Edge {
    int from;
    int to;
};

extern "C" __global__ void kernel_entry(Edge* graph_edges, float* graph_nodes, int* node_count, int* edge_count) {
    int node_id = blockIdx.x;

    if (node_id >= *node_count) return;

    float* edge_weights = &graph_nodes[node_id * (*edge_count + 1)];

    for (int i = 0; i <= *edge_count; ++i) { // Change from < to <=
        Edge e = graph_edges[i];
        if (e.from == node_id || e.to == node_id) {
            int neighbor = e.from == node_id ? e.to : e.from;
            float speed_limit = graph_nodes[neighbor * (*edge_count + 1)];
            edge_weights[i] = speed_limit / (speed_limit + 10.0f);
        } else {
            edge_weights[i] = 0.0f;
        }
    }

    edge_weights[*edge_count] = -1.0f; // Mark as processed
}
