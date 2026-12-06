// task: Initialize pheromone matrix to a constant value (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromone_matrix: pointer to the 2D pheromone matrix
// bounds: pheromone_matrix is allocated with dimensions [rows][cols]
// launch: grid size should be (rows, cols), block size can be any valid CUDA block configuration

__device__ __inline__ void safe_store(double* ptr, double value) {
    if (ptr) *ptr = value;
}

extern "C" __global__ void kernel_entry(double* pheromone_matrix, int rows, int cols, double init_value) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row <= rows && col < cols) {  // Out-of-bounds read introduced here
        safe_store(&pheromone_matrix[row * cols + col], init_value);
    }
}
