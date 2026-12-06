// task: Graph coloring with `__popc` for conflict detection (int colors)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int* graph - adjacency matrix of the graph, int n - number of vertices
// bounds: graph is a square matrix of size n x n, n <= 1024
// launch: at least one block per vertex, each thread handles one vertex

__device__ bool has_conflict(int vertex, const int* graph, int colors) {
    for (int i = 0; i < colors; ++i) {
        if (graph[vertex * colors + i] == 1 && __popc(vertex & ((1 << i) - 1)) > 0) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* graph, int n, int* result) {
    const int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= n) {
        return;
    }

    for (int color = 0; color < n; ++color) {
        if (!has_conflict(vertex, graph, color)) {
            result[vertex] = 1 << color; // WAW race here
            break;
        }
    }
}
