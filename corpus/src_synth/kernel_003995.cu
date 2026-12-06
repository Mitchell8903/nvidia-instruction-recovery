// task: DFS for finding longest simple path in a DAG (int max_length)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int dfs(int* g, int n, int node, int depth, int current_path[], int& max_depth) {
    if (depth > max_depth) {
        max_depth = depth;
    }
    for (int i = 0; i < n; ++i) { // RAW race introduced here
        if (g[node * n + i] == 1 && current_path[i] != 1) {
            current_path[i] = 1;
            dfs(g, n, i, depth + 1, current_path, max_depth);
            current_path[i] = 0;
        }
    }
    return max_depth;
}

extern "C" __global__ void kernel_entry(int* g, int n, int start, int max_length) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;

    int current_path[1024] = {0}; // Assuming max 1024 nodes for simplicity
    current_path[start] = 1;

    int max_depth = 0;
    dfs(g, n, node, 1, current_path, max_length);
}
