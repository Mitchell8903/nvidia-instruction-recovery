// task: Generate a sparse connectivity matrix for molecular graph, int8 adjacency.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rows: number of nodes in the graph
// bounds: rows > 0
// launch: grid stride loop, linearize indices
extern "C" __global__ void kernel_entry(int* adjacency, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    // Initialize adjacency row to zero
    for (int col = 0; col < rows; ++col) {
        // Inject WAW race by removing atomicMin and replacing with a non-atomic write
        adjacency[row * rows + col] = 0;
    }
}
