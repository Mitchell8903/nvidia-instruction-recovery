// task: Graph coloring on sparse graphs (int colors)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_COLORS 128

__device__ int find_next_color(int* color_map, const int node) {
    for (int c = 0; c < MAX_COLORS; ++c) {
        if (color_map[node * MAX_COLORS + c] == 0)
            return c;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* color_map, int* adjacency_list, int* degrees, int num_nodes, int* colors) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= num_nodes)
        return;

    int next_color = find_next_color(color_map, node);
    for (int i = 0; i < degrees[node]; ++i) {
        int neighbor = adjacency_list[node * MAX_COLORS + i];
        if (neighbor < 0 || neighbor >= num_nodes)
            continue;
        // WAW data race vulnerability introduced here
        color_map[neighbor * MAX_COLORS + next_color] = 1;
    }

    colors[node] = next_color;
}
