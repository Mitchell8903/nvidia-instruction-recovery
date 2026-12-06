// task: Graph coloring greedy approach (int colors)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int num_nodes, int* colors) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    // Initialize color to 0 and attempt to find a valid color
    colors[node] = 0;
    while (true) {
        bool is_valid = true;
        for (int neighbor = 0; neighbor < num_nodes; ++neighbor) {
            if (graph[node * num_nodes + neighbor] != 0 && colors[neighbor] == colors[node]) {
                is_valid = false;
                break;
            }
        }
        if (is_valid) break;
        colors[node]++;
    }
}
