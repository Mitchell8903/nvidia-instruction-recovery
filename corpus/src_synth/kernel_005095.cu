// task: Search `float` array for a specific element in an adjacency list (graph search, BFS-like first discovery)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* graph, // [in] Adjacency list of the graph, each entry is a float value
    int* visited,       // [out] Visited array to mark discovered nodes
    int start_node,     // [in] Starting node for search
    int num_nodes)      // [in] Number of nodes in the graph
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    __shared__ float shared_graph[256];

    if (tid < 256 && tid < num_nodes) {
        shared_graph[tid] = graph[tid];
    }
    __syncthreads();

    for (int i = bid; i < num_nodes; i += grid_size) {
        int current_node = i;
        float value_to_find = start_node;

        while (current_node != -1 && visited[current_node] == 0) {
            if (shared_graph[current_node] == value_to_find) {
                visited[current_node] = 1;
                break;
            }

            // Assuming each node points to its neighbor in the array
            current_node = static_cast<int>(shared_graph[current_node]);
        }
    }
}
