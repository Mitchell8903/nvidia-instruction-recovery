// task: SCC component output based on reverse postorder (int component_label)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* visited, int n, int component_label) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (visited[idx] == 0) {
        visited[idx] = component_label;
        // Grid-stride loop to visit all connected nodes
        for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
            int neighbor = graph[i];
            if (neighbor != -1 && visited[neighbor] == 0) {
                visited[neighbor] = component_label;
            }
        }
    }
}
