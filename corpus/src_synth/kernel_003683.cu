// task: Subgraph isomorphism counting (int matches)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* g_nodes, int* g_edges, int* g_adj, int g_size,
    const char* p_nodes, int* p_edges, int* p_adj, int p_size) {
    
    int node_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_idx >= g_size) return;

    __shared__ char s_g_node[1024];
    __shared__ char s_p_node[1024];
    __shared__ int s_g_edge[1024];
    __shared__ int s_g_adj[1024 * 1024 / sizeof(int)];
    __shared__ int s_p_edge[1024];
    __shared__ int s_p_adj[1024 * 1024 / sizeof(int)];

    // Load data into shared memory
    s_g_node[threadIdx.x] = g_nodes[node_idx];

    int match_count = 0;
    for (int pi = 0; pi < p_size; ++pi) {
        s_p_node[threadIdx.x] = p_nodes[pi];

        if (s_g_node[threadIdx.x] != s_p_node[threadIdx.x]) continue;

        // Check edges and adjacency
        bool is_isomorphic = true;
        for (int gi = 0; gi < g_size && is_isomorphic; ++gi) {
            if (g_adj[node_idx * g_size + gi] == 1) {
                int gi_nei_count = 0;
                for (int gj = 0; gj < g_size; ++gj) {
                    if (g_adj[gi * g_size + gj] == 1) {
                        ++gi_nei_count;
                    }
                }

                int pi_nei_count = 0;
                for (int pj = 0; pj < p_size; ++pj) {
                    if (p_adj[pi * p_size + pj] == 1) {
                        ++pi_nei_count;
                    }
                }

                if (gi_nei_count != pi_nei_count) {
                    is_isomorphic = false;
                    continue;
                }

                for (int gj = 0; gj < g_size && is_isomorphic; ++gj) {
                    if (g_adj[gi * g_size + gj] == 1) {
                        int gj_nei_idx = gj > gi ? gj : gj - 1;
                        int pi_nei_idx = pi_nei_count >= gj_nei_idx + 1 ? gj_nei_idx + 1 : gj_nei_idx;

                        if (p_adj[pi * p_size + pi_nei_idx] != g_adj[gj * g_size + gj]) {
                            is_isomorphic = false;
                        }
                    }
                }
            }
        }

        if (is_isomorphic) {
            atomicAdd(&match_count, 1);
        }
    }

    // Removed __syncthreads() here to introduce WAR race
}
