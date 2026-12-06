// task: BFS for undirected graph, processing all neighbors (int levels)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool is_valid(int idx, int size) {
    return idx >= 0 && idx < size;
}

extern "C" __global__ void kernel_entry(
    const int* graph,
    const int* degrees,
    const int* levels,
    int* visited,
    int level,
    int num_nodes
) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (!is_valid(node, num_nodes)) {
        return;
    }

    __shared__ bool shared_visited[256];
    shared_visited[threadIdx.x] = visited[node] != 0;
    __syncthreads();

    if (levels[node] == level) {
        int start = node * degrees[node];
        for (int i = threadIdx.x; i < degrees[node]; i += blockDim.x) {
            int neighbor = graph[start + i];
            if (is_valid(neighbor, num_nodes)) {
                visited[neighbor] = level + 1; // WAW race here
                shared_visited[neighbor % 256] = true;
            }
        }
    }

    __syncthreads();
}
