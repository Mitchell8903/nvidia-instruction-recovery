// task: Community detection with modularity optimization (float modularity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   communities: int*, out degree counts: int*, node count: int, edge count: int, adjacency matrix: float*
// bounds: node count <= 1024, edge count <= 512 * 1024
// launch: gridDim.x = ceil(node_count / blockDim.x), blockDim.x = min(1024, node_count)
extern "C" __global__ void kernel_entry(int* communities, int* out_degree_counts, int node_count, int edge_count, float* adjacency_matrix) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= node_count) return;

    __shared__ int shared_communities[1024];
    __shared__ float shared_out_degrees[1024];

    // Load data into shared memory
    shared_communities[threadIdx.x] = communities[idx];
    shared_out_degrees[threadIdx.x] = out_degree_counts[idx];
    __syncthreads();

    int community_id = shared_communities[threadIdx.x];
    float current_modularity = 0.0f;

    // Calculate modularity for the current node
    for (int j = 0; j < edge_count; ++j) {
        if (adjacency_matrix[j] != 0.0f) {
            int src = j / node_count;
            int dst = j % node_count;
            if (src == idx || dst == idx) continue;

            float weight = adjacency_matrix[j];
            int src_community = shared_communities[src];
            int dst_community = shared_communities[dst];

            if (community_id == src_community && community_id == dst_community) {
                current_modularity += weight;
            } else if (src_community == dst_community) {
                current_modularity -= weight / 2.0f;
            }
        }
    }

    __syncthreads();

    // Reduce modularity across threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            current_modularity += shared_out_degrees[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        communities[idx] = community_id;
        out_degree_counts[idx] = static_cast<int>(current_modularity);
    }
}
