// task: DFS tree construction with parent array (int parents)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void dfs(int u, int* g, int* parents, bool* visited) {
    visited[u] = true; // WAW race here: multiple threads can write to the same index of visited
    for (int v = 0; v < 32; ++v) { // Assuming max degree is 32 for simplicity
        if (g[u * 32 + v]) {
            if (!visited[v]) {
                parents[v] = u;
                dfs(v, g, parents, visited);
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* g, int n, int* parents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    bool visited[32] = {false}; // Assuming max degree is 32 for simplicity
    dfs(idx, g, parents, visited);
}
