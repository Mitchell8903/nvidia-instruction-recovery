// task: DFS for checking if a graph is a tree (bool is_tree)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph: input graph adjacency matrix, vertices: number of vertices
// bounds: vertices > 0
// launch: dynamic shared memory required

__device__ bool dfs(int* graph, int u, int parent, int* visited, int n) {
    if (visited[u]) return false;
    visited[u] = true;

    for (int v = 0; v < n; ++v) {
        if (graph[u * n + v] && v != parent) {
            if (!dfs(graph, v, u, visited, n)) return false;
        }
    }

    return true;
}

extern "C" __global__ void kernel_entry(int* graph, int vertices, bool* is_tree) {
    extern __shared__ int shared_visited[];
    int tid = threadIdx.x;
    int nid = blockIdx.x * blockDim.x + threadIdx.x;

    if (nid >= vertices) return;

    int* visited = shared_visited + tid;
    *is_tree = true;

    for (int i = 0; i < vertices && *is_tree; ++i) {
        visited[i] = false;
    }

    // Removed __syncthreads() here
    if (tid == 0) {
        *is_tree = dfs(graph, nid, -1, visited, vertices);
    }
}
