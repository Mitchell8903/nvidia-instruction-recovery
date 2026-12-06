// task: Graph coloring with a custom heuristic (int colors)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* graph_data, int vertices, char* colors) {
    int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= vertices) return;

    // Initialize color assignment to 0
    colors[vertex] = 0;

    // Try assigning colors in a custom heuristic order
    for (int c = 1; c <= colors[vertices]; ++c) { // Change here: remove bounds guard
        bool valid_color = true;
        int* row_start = reinterpret_cast<int*>(graph_data + vertex * vertices);
        for (int neighbor = 0; neighbor < vertices && valid_color; ++neighbor) {
            if (row_start[neighbor] == 1 && c == colors[neighbor]) {
                valid_color = false;
            }
        }
        if (valid_color) {
            colors[vertex] = c;
            break;
        }
    }

    // Ensure memory is written before the next thread
    __syncthreads();
}
