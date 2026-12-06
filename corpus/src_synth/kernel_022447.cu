// task: Read pheromone matrix using __ldg for cached global memory access (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* pheromones - pointer to the pheromone matrix, [rows * cols]
// bounds: rows > 0, cols > 0, thread index must be within bounds
// launch: grid-stride loop over rows and columns

extern "C" __global__ void kernel_entry(float* pheromones, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col <= cols) { // Out-of-bounds write
        float value = __ldg(&pheromones[row * cols + col]);
        pheromones[row * cols + col] = value; // Write one past the allocated range
        // use 'value' as needed
    }
}
