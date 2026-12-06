// task: Community detection using Louvain method (int community IDs)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* graph,  // args: adjacency matrix of the graph
    const float* weights,  // args: edge weights
    const int* degrees,  // args: degrees of each node
    int* communities,  // args: community IDs for each node
    const int num_nodes,  // args: number of nodes in the graph
    const int max_iter  // args: maximum number of iterations
) {
    const int tid = threadIdx.x;
    const int nid = blockIdx.x * blockDim.x + threadIdx.x;

    if (nid >= num_nodes) return;

    __shared__ int shared_communities[256];
    shared_communities[tid] = communities[nid];
    __syncthreads();

    for (int iter = 0; iter < max_iter; ++iter) {
        int best_community = shared_communities[tid];
        float best_gain = -1.0f;

        for (int neighbor_idx = tid; neighbor_idx <= degrees[nid]; neighbor_idx += blockDim.x) { // Out-of-bounds read here
            const int neighbor = graph[nid * num_nodes + neighbor_idx];
            if (neighbor >= nid) continue;  // avoid double counting

            int neighbor_community = shared_communities[neighbor];
            float gain = 0.0f;

            for (int j = tid; j < degrees[nid]; j += blockDim.x) {
                const int node_j = graph[nid * num_nodes + j];
                if (node_j == neighbor) continue;
                const float weight_nj = weights[nid * num_nodes + j];

                if (neighbor_community == shared_communities[node_j]) {
                    gain -= weight_nj;
                }

                if (best_community == shared_communities[node_j]) {
                    gain += weight_nj;
                }
            }

            __syncthreads();

            if (gain > best_gain) {
                best_gain = gain;
                best_community = neighbor_community;
            }

            __syncthreads();
        }

        if (shared_communities[tid] != best_community) {
            shared_communities[tid] = best_community;
            communities[nid] = best_community;
        }
    }
}
