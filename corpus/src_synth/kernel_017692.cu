// task: Initialize 2D occupancy grid with float probabilities.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   width: width of the grid in cells
// bounds: width > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, blockIdx.x * blockDim.x < width

extern "C" __global__ void kernel_entry(int* probabilities, int width) {
    const int cell_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_index >= width) return;

    probabilities[cell_index] = 0; // Initialize to 0 as probability
}
