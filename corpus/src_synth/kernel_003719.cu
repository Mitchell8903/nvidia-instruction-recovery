// task: Graph neural network message passing for node classification (float features)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h_features: [n_nodes] float - node features
// bounds: n_nodes <= 1024
// launch: grid-stride loop, 1 block per node

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* h_features) {
    int node_id = blockIdx.x;
    if (node_id >= gridDim.x) return;

    float sum_features[3] = {0.0f, 0.0f, 0.0f};
    for (int neighbor_id = 0; neighbor_id <= gridDim.x; ++neighbor_id) { // Remove bounds guard
        if (neighbor_id == node_id) continue;
        float dist = distance(h_features[node_id * 3], h_features[node_id * 3 + 1],
                             h_features[neighbor_id * 3], h_features[neighbor_id * 3 + 1]);
        if (dist < 2.0f) {
            sum_features[0] += h_features[neighbor_id * 3];
            sum_features[1] += h_features[neighbor_id * 3 + 1];
            sum_features[2] += h_features[neighbor_id * 3 + 2];
        }
    }

    __syncthreads();

    h_features[node_id * 3] = sum_features[0];
    h_features[node_id * 3 + 1] = sum_features[1];
    h_features[node_id * 3 + 2] = sum_features[2];

    __syncthreads();
}
