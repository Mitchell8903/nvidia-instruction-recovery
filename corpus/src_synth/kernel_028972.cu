// task: Query 3D KD-tree for nearest neighbor (float, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* tree, float* query, float* result, int depth, int num_nodes, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int node_idx = 0;
    float min_dist = __FLT_MAX__;
    for (int d = 0; d < depth && node_idx < num_nodes; ++d) {
        float dist = tree[node_idx * 2] - query[idx];
        if (dist > 0) {
            node_idx = node_idx * 2 + 1;
        } else {
            node_idx = node_idx * 2 + 2;
        }
        __syncthreads(); // Added synchronization barrier
        min_dist = fmin(min_dist, dist);
    }

    result[idx] = min_dist;
}
