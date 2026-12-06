// task: Batched graph coloring (int colors)
// injection_type: safe

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 32

// args:   node_count: number of nodes in the graph
// bounds: node_count > 0, each node has a valid color value
// launch: gridDim.x * blockDim.x >= node_count
extern "C" __global__ void kernel_entry(int* colors, int* neighbors, int* degrees, int node_count) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= node_count) return;

    // Shared memory for storing neighbors of the current thread's node
    __shared__ int shared_neighbors[THREADS_PER_BLOCK];
    int degree = degrees[tid];
    if (degree < THREADS_PER_BLOCK) {
        for (int i = 0; i < degree; ++i) {
            shared_neighbors[i] = neighbors[tid * degree + i];
        }
    }
    __syncthreads();

    // Initialize the current thread's node color to -1 (unassigned)
    int current_color = -1;

    // Try each possible color for the current node
    for (int color = 0; color < colors[tid]; ++color) {
        bool is_valid = true;
        for (int i = 0; i < degree; ++i) {
            if (colors[shared_neighbors[i]] == color) {
                is_valid = false;
                break;
            }
        }
        if (is_valid) {
            current_color = color;
            break;
        }
    }

    // Assign the valid color to the current node
    colors[tid] = current_color;
}
