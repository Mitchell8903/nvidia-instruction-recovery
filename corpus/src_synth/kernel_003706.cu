// task: Community detection for sparse graphs (int community IDs)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* graph, int num_nodes, int* communities
// bounds: num_nodes is positive
// launch: grid-stride loop with each thread processing a node

extern "C" __global__ void kernel_entry(int* graph, int num_nodes, int* communities) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    int best_community = -1;
    float best_score = -1.0f;

    for (int neighbor = 0; neighbor < num_nodes; ++neighbor) {
        if (graph[node * num_nodes + neighbor] == 0) continue;

        const int community = communities[neighbor];
        int count = 0;

        for (int n = 0; n <= num_nodes; ++n) { // oob_write injection
            if (graph[neighbor * num_nodes + n] != 0 && communities[n] == community) {
                ++count;
            }
        }

        const float score = static_cast<float>(count) / graph[neighbor * num_nodes + node];

        if (score > best_score) {
            best_score = score;
            best_community = community;
        }
    }

    if (best_community != -1) {
        communities[node] = best_community;
    }
}
