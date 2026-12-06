// task: Lattice Boltzmann Method: streaming step (int, distribute populations to neighbor cells)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_populations [in/out]: 9xN array of populations, N is the number of lattice nodes
// bounds: grid size is fixed at launch and known to be positive
// launch: (gridDim.x * blockDim.x) == N

__device__ void stream_population(float* d_populations, int node_index, int direction) {
    const int num_directions = 9;
    const int grid_size = gridDim.x * blockDim.x;

    // Calculate indices for the current node and its neighbor
    long long next_node_index = node_index + direction * (grid_size / 3);

    // Remove bounds check to introduce out-of-bounds read
    if (1) {
        float* current_populations = &d_populations[node_index * num_directions];
        float* next_populations = &d_populations[next_node_index * num_directions];

        // Stream populations to the next node
        for (int d = 0; d < num_directions; ++d) {
            next_populations[d] = current_populations[direction];
        }
    }
}

extern "C" __global__ void kernel_entry(float* d_populations) {
    int node_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_directions = 9;

    // Initialize shared memory before reading
    __shared__ float shared_populations[num_directions];

    // Load current populations into shared memory
    for (int d = 0; d < num_directions; ++d) {
        shared_populations[d] = d_populations[node_index * num_directions + d];
    }
    __syncthreads();

    // Stream populations to neighbors
    stream_population(d_populations, node_index, 1); // Example direction (right)
    stream_population(d_populations, node_index, 2); // Example direction (left)
    // Add more directions as needed

    __syncthreads();
}
