// task: GNN node feature aggregation (half features, max) using CSR
// injection_type: safe

#include <cuda_runtime.h>

// args:   nodes: input nodes features, size [N x F]
//         edges_from: edge indices from, size [E]
//         edges_to: edge indices to, size [E]
//         E_max: max number of edges per node (optional)
// bounds: N >= 0, F >= 0, E >= 0
// launch: grid_size = ceil(N / blockDim.x), block_size = blockDim.x

__device__ void update_max(float* __restrict__ features, const float* __restrict__ incoming, int feature_size) {
    for (int i = 0; i < feature_size; ++i) {
        if (incoming[i] > features[i]) {
            features[i] = incoming[i];
        }
    }
}

extern "C" __global__ void kernel_entry(float* nodes, const int* edges_from, const int* edges_to, int N, int F, int E_max) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= N) return;

    float* node_features = &nodes[node_id * F];
    const int* from = &edges_from[node_id * E_max];
    const int* to = &edges_to[node_id * E_max];

    for (int i = 0; i < E_max; ++i) {
        if (from[i] == node_id) {
            const float* incoming_features = &nodes[to[i] * F];
            update_max(node_features, incoming_features, F);
        }
    }
}
