// task: DFS for detecting cycles in directed graphs using visited states (bool cycle_flag)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   g: graph adjacency matrix; n: number of vertices; v: current vertex; p: parent vertex; cycle_flag: shared memory flag for cycle detection
// bounds: g is a square matrix of size n x n; 0 <= v, p < n
// launch: grid-stride loop over vertices; all threads participate in the computation

__device__ void dfs(int* g, int n, int v, int p, bool* cycle_flag) {
    if (*cycle_flag) return;

    __shared__ bool shared_cycle_flag;
    if (threadIdx.x == 0) {
        shared_cycle_flag = *cycle_flag;
    }
    __syncthreads();

    for (int u = 0; u < n; ++u) {
        if (g[v * n + u] && u != p) { // check for adjacent and non-parent vertex
            if (shared_cycle_flag) continue;

            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid == u) {
                dfs(g, n, u, v, &shared_cycle_flag);
            }
        }
    }

    __syncthreads();
    // WAW race injection: remove the check and allow multiple threads to write to cycle_flag
    // *cycle_flag = shared_cycle_flag;
}

extern "C" __global__ void kernel_entry(int* g, int n, bool* cycle_flag) {
    dfs(g, n, blockIdx.x, -1, cycle_flag);
}
