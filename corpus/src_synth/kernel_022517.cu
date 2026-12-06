// task: MMAS pheromone re-initialization to tau_max if population variance is low (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *pheromones - Pointer to the pheromone matrix
//         int rows - Number of rows in the pheromone matrix
//         int cols - Number of columns in the pheromone matrix
//         float *population_variance - Pointer to the population variance scalar
//         float tau_max - Maximum pheromone value
// bounds: 0 < rows <= MAX_ROWS, 0 < cols <= MAX_COLS, population_variance is valid pointer
// launch: blockDim.x * blockDim.y == rows, gridDim.x * gridDim.y == cols

__device__ float calculate_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float *pheromones, int rows, int cols, float *population_variance, float tau_max) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    for (int col = blockIdx.x * blockDim.x; col <= cols; col += blockDim.x * gridDim.x) { // Change < to <=
        if (col < cols) {
            pheromones[row * cols + col] = (*population_variance < 1.0f) ? tau_max : pheromones[row * cols + col];
        }
    }
}
