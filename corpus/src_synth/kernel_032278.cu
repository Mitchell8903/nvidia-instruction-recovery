// task: Calculate network robustness (float, connectivity metric, graph traversal).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   connectivity_matrix: float*, N x N matrix representing the network
// bounds: N > 0
// launch: grid size and block size must be at least (N+255)/256 and 256 respectively to cover all nodes

__device__ bool visit_node(float* connectivity_matrix, int node, char* visited, int N) {
    if (visited[node] == 1) return false;
    visited[node] = 1; // Removed synchronization barrier here
    for (int i = 0; i < N; ++i) {
        if (connectivity_matrix[node * N + i] > 0 && !visited[i]) {
            if (!visit_node(connectivity_matrix, i, visited, N)) return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* connectivity_matrix, char* visited, int N) {
    int node = blockIdx.x * blockDim.x + threadIdx.x - 1;
    if (node < 0 || node >= N) return;

    bool result = visit_node(connectivity_matrix, node, visited, N); // Removed synchronization barrier here
    if (!result) {
        visited[node] = -1; // Mark as non-robust
    }
}
