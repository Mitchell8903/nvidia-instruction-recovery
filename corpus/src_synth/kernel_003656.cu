// task: DFS for finding bridge edges (int edge IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void dfs(int* adjList, int* visited, int* parent, int* low, int* ids, int v, int id) {
    __shared__ int s_id;
    if (threadIdx.x == 0) {
        s_id = id++;
    }
    // Removed __syncthreads() here
    visited[v] = 1;
    low[v] = s_id;
    ids[v] = s_id;

    int offset = adjList[v];
    for (int i = offset; i < adjList[v + 1]; ++i) {
        int u = adjList[i];
        if (!visited[u]) {
            parent[u] = v;
            dfs(adjList, visited, parent, low, ids, u, id);
            low[v] = min(low[v], low[u]);
            if (low[u] > ids[v]) {
                // Bridge edge
                // Handle bridge edge logic here
            }
        } else if (u != parent[v]) {
            low[v] = min(low[v], low[u]);
        }
    }
}

extern "C" __global__ void kernel_entry(int* adjList, int nVertices, int* visited, int* parent, int* low, int* ids) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nVertices) {
        dfs(adjList, visited, parent, low, ids, v, 0);
    }
}
