// task: Graph querying: finding diameter of a component (int diameter)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int bfs_distance(const int* __restrict__ adj_list, const int* __restrict__ degrees, char* visited, int num_nodes, int start_node) {
    int dist = 0;
    while (start_node != -1) {
        for (int i = 0; i < degrees[start_node]; ++i) {
            int neighbor = adj_list[start_node * 2 + i];
            if (!visited[neighbor]) {
                visited[neighbor] = 1;
                start_node = neighbor;
                dist++;
                break;
            }
        }
    }
    return dist;
}

extern "C" __global__ void kernel_entry(const int* graph_data, const int* degrees, char* visited, int num_nodes, int* diameter) {
    extern __shared__ char shared_visited[];
    char my_visited = 0;

    int start_node = blockDim.x * blockIdx.x + threadIdx.x;
    if (start_node >= num_nodes) return;

    // Initialize shared memory
    shared_visited[threadIdx.x] = 0;
    __syncthreads();

    my_visited = bfs_distance(graph_data, degrees, visited, num_nodes, start_node);
    shared_visited[threadIdx.x] = my_visited;
    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent barrier
    }

    *diameter = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        *diameter = max(*diameter, shared_visited[i]);
    }
}
