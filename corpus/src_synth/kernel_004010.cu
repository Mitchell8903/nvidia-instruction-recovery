// task: BFS level propagation using shared memory for small frontiers (int levels)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_index - int, starting node index
// bounds: gridDim.x * blockDim.x must be greater than or equal to the number of nodes
// launch: 1D block and grid size with a large enough grid to cover all nodes
extern "C" __global__ void kernel_entry(int* graph, int* levels, int* frontier, int* visited, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_nodes) return;

    if (visited[idx] == 0 && levels[idx] != -1) {
        visited[idx] = 1;
        __syncthreads();

        for (int neighbor = graph[idx]; neighbor < graph[idx + 1]; ++neighbor) {
            int node = frontier[neighbor];
            if (visited[node] == 0 && levels[node] == -1) {
                levels[node] = levels[idx] + 1;
                __syncthreads();
            }
        }

        __syncthreads();
    }
}
