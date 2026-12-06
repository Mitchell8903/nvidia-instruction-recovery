// task: Update pheromone matrix by summing individual ant contributions (double).
// injection_type: raw_data_race

// args:   pheromoneMatrix: double* - Pointer to the pheromone matrix in global memory.
// bounds: pheromoneMatrix is a 2D array of size rows x cols, where rows and cols are positive integers.
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

#include <cuda_runtime.h>

__device__ void updatePheromone(double* __restrict__ pheromoneMatrix, const double* __restrict__ contributions, int row, int col, int rows, int cols) {
    long long idx = (long long)row * cols + col;
    if (idx >= 0 && idx < rows * cols) {
        atomicAdd(&pheromoneMatrix[idx], contributions[row * cols + col]);
    }
}

extern "C" __global__ void kernel_entry(double* pheromoneMatrix, const double* contributions, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        updatePheromone(pheromoneMatrix, contributions, row, col, rows, cols);
    }
}
