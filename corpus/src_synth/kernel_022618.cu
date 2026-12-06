// task: Fuse pheromone matrix read and desirability exponentiation (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromone_matrix: input double matrix, desirability: exponent for pheromones, output_matrix: output double matrix
// bounds: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols
// launch: 1D or 2D grid with enough threads to cover the entire pheromone_matrix

extern "C" __global__ void kernel_entry(double* pheromone_matrix, double desirability, double* output_matrix, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        double pheromone_value = pheromone_matrix[row * cols + col];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output_matrix[row * cols + col] = pow(pheromone_value, desirability);
    }
}
