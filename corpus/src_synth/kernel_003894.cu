// task: PageRank for heterogeneous graphs (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ranks, const int* out_degrees, const int* edges, int n_nodes, float dampening_factor, float tolerance) {
    __shared__ float s_ranks[1024];
    
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n_nodes) return;

    // Initialize shared memory
    s_ranks[threadIdx.x] = ranks[node];

    float new_rank = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        int dest_node = edges[i * n_nodes + node];
        if (dest_node >= 0) {
            new_rank += s_ranks[dest_node] / out_degrees[dest_node];
        }
    }

    // Apply damping factor
    new_rank = (1.0f - dampening_factor) + dampening_factor * new_rank;

    // Write back to global memory without synchronization
    ranks[node] = new_rank;
}
