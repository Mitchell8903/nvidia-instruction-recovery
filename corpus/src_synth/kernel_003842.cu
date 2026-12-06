// task: CC for large graphs using batched processing (int component IDs)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* nodes, const char* edge_ids, const float* weights, int* out_ids, float* out_weights, long long num_nodes, long long num_edges, int batch_size) {
    const long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes * batch_size) return;

    const long long node_offset = node_id * num_edges;
    __shared__ float shared_weights[256];
    int shared_ids[256];

    for (int i = 0; i < blockDim.x; ++i) {
        if (node_id + i < num_nodes * batch_size && node_id + i >= 0) {
            const long long edge_offset = node_offset + edge_ids[node_id + i];
            shared_weights[i] = weights[edge_offset];
            shared_ids[i] = nodes[edge_offset];
        } else {
            shared_weights[i] = -1.0f; // Invalid weight
            shared_ids[i] = -1;       // Invalid ID
        }
    }
    __syncthreads();

    for (int j = 0; j < blockDim.x / 2; j++) {
        if (shared_ids[j] >= 0 && (j + 1 == blockDim.x || shared_ids[j + 1] >= 0)) {
            int dst_id = shared_ids[j];
            float dst_weight = shared_weights[j];

            for (int k = 0; k < blockDim.x / 2; k++) {
                if (shared_ids[k + blockDim.x / 2] >= 0 && (k + blockDim.x / 2 + 1 == blockDim.x || shared_ids[k + blockDim.x / 2 + 1] >= 0)) {
                    int src_id = shared_ids[k + blockDim.x / 2];
                    float src_weight = shared_weights[k + blockDim.x / 2];

                    if (dst_id < num_nodes * batch_size && dst_id >= 0 && src_id < num_nodes * batch_size && src_id >= 0) {
                        out_ids[dst_id + 1] = src_id; // Out-of-bounds write
                        out_weights[dst_id + 1] = src_weight + dst_weight;
                    }
                }
            }
        }
    }
}
