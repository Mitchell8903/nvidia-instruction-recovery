// task: Initialize int population representing a 2D grid of values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridDim.x - number of columns in the grid
// bounds: gridDim.x > 0
// launch: (gridDim.x, 1, 1)
extern "C" __global__ void kernel_entry(int* population, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= width) return;

    // Initialize the value at this position in the grid
    population[idx] = 0; // Example initialization: set to zero
}
