// task: DFS for searching specific subgraph patterns (bool pattern_found)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_nodes: input graph nodes, g_edges: input graph edges, num_nodes: number of nodes, num_edges: number of edges, pattern_nodes: pattern nodes, pattern_size: size of pattern, max_depth: maximum search depth
// bounds: num_nodes > 0, num_edges >= 0, pattern_size > 0, max_depth >= 1
// launch: grid-stride loop with block size (Bx, By, Bz) such that Bx*By*Bz >= num_nodes

__device__ bool dfs_helper(char* g_nodes, char* g_edges, int* g_offsets, int node_idx, char* visited, int depth, int pattern_size) {
    if (depth == pattern_size - 1) return true;
    for (int i = g_offsets[node_idx]; i < g_offsets[node_idx + 1]; ++i) {
        int neighbor = g_edges[i];
        if (!visited[neighbor]) {
            visited[neighbor] = 1; // Out-of-bounds write: should be `if (neighbor < 256)`
            if (dfs_helper(g_nodes, g_edges, g_offsets, neighbor, visited, depth + 1, pattern_size)) return true;
            visited[neighbor] = 0;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(char* g_nodes, char* g_edges, int* g_offsets, char* pattern_nodes, int num_nodes, int num_edges, int pattern_size, int max_depth) {
    bool pattern_found = false;
    long long node_idx = (blockIdx.x * blockDim.x + threadIdx.x) * blockDim.y * blockDim.z + blockIdx.y * blockDim.y + threadIdx.y;
    if (node_idx >= num_nodes) return;

    char visited[256] = {0}; // Assuming max number of nodes is 256
    visited[node_idx] = 1;
    pattern_found |= dfs_helper(g_nodes, g_edges, g_offsets, node_idx, visited, 0, pattern_size);
    visited[node_idx] = 0;

    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        extern __shared__ char shared_visited[];
        for (int i = 1; i < blockDim.z; ++i) {
            shared_visited[i * blockDim.y + threadIdx.y] = visited[i * blockDim.y + threadIdx.y];
        }
        __syncthreads();
    }
}
