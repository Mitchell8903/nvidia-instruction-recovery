// task: PageRank for graph with varying edge weights (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* out_ranks, const int* in_degrees, const float* edge_weights, int n_nodes, int n_edges) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= n_nodes) return;

    float new_rank = 0.0f;
    for (int i = 0; i < n_edges; ++i) {
        int src, dst;
        float weight;
        // Unpack edge data
        src = static_cast<int>((static_cast<long long>(node_id) * n_nodes + i) / sizeof(int));
        dst = static_cast<int>((static_cast<long long>(node_id) * n_nodes + i) % sizeof(int)) / sizeof(float);
        weight = static_cast<float>((static_cast<long long>(node_id) * n_nodes + i) % sizeof(float));

        if (dst == node_id) {
            new_rank += edge_weights[i] / in_degrees[src];
        }

        out_ranks[node_id] = static_cast<int>(new_rank);  // Removed __syncthreads()
    }
}
