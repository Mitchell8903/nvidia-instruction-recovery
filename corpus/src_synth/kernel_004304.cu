// task: Graph transformation: complement graph generation (bool edge_exists)
// injection_type: safe

#include <cuda_runtime.h>

// args:   bool* edge_exists - input/output array of edge existence flags
// bounds: gridDim.x * blockDim.x >= num_nodes^2, each thread computes one element
// launch: 1D grid with size num_nodes^2 / (blockDim.x * blockDim.y)
extern "C" __global__ void kernel_entry(bool* edge_exists) {
    const int node_size = gridDim.x * blockDim.x;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < node_size) {
        // Calculate row and column indices
        const int row = index / blockDim.y;
        const int col = index % blockDim.y;

        // Bounds check for matrix access
        if (row < node_size && col < node_size) {
            // Complement the edge existence flag
            edge_exists[index] = !edge_exists[index];
        }
    }
}
