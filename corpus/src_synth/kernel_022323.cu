// task: Initialize pheromone matrix with inverse of initial best path length (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromone_matrix, float initial_best_path_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int matrix_size = gridDim.x * blockDim.x;

    if (idx >= matrix_size) {
        return;
    }

    pheromone_matrix[idx] = 1.0f / initial_best_path_length; // Vulnerability: Out-of-bounds write
}
