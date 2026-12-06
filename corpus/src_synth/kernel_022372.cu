// task: MMAS pheromone update: reinitialize matrix to tau_max if stagnation (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double *pheromones - input/output matrix of pheromones
//        int rows - number of rows in the pheromone matrix
//        int cols - number of columns in the pheromone matrix
// bounds: 0 <= rows, cols < 32768 (due to limitation on shared memory size)
// launch: Grid stride loop with block size of (16, 16) and dynamic grid size

extern "C" __global__ void kernel_entry(double *pheromones, int rows, int cols, double tau_max, double stagnation_threshold) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        __shared__ double shared_pheromones[16][16];
        long long idx = static_cast<long long>(row) * cols + col;
        shared_pheromones[threadIdx.y][threadIdx.x] = pheromones[idx];

        __syncthreads();

        if (shared_pheromones[threadIdx.y][threadIdx.x] < stagnation_threshold) {
            shared_pheromones[threadIdx.y][threadIdx.x + 1] = tau_max; // Out-of-bounds write
        }

        __syncthreads();

        pheromones[idx] = shared_pheromones[threadIdx.y][threadIdx.x];
    }
}
