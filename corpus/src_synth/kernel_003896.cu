// task: DFS for reachability on very deep graphs (bool reachable)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool dfs(int* graph, int* visited, int node, int target) {
    if (node == target) return true;
    visited[node] = 1;
    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        int neighbor = graph[i];
        if (neighbor != -1 && !visited[neighbor]) {
            if (dfs(graph, visited, neighbor, target)) return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* graph, int* visited, int startNode, int targetNode) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= gridDim.x * blockDim.x) return;

    if (!visited[node]) {
        bool result = dfs(graph, visited, node, targetNode);
        if (result) {
            // Mark the entire block as reachable
            for (int i = 0; i < blockDim.x; ++i) {
                int tid = threadIdx.x + i;
                if (tid < gridDim.x * blockDim.x) {
                    visited[tid] = 1;
                }
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
