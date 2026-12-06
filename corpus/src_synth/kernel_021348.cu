// task: Evaporate pheromones using shared memory for sub-matrix block
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* d_pheromone, float evaporate_rate, int rows, int cols
// bounds: rows and cols must be positive and multiples of blockDim.x and blockDim.y respectively
// launch: gridDim.x * blockDim.x must equal rows, gridDim.y * blockDim.y must equal cols

extern "C" __global__ void kernel_entry(float* d_pheromone, float evaporate_rate, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    extern __shared__ float shared_pheromones[];

    if (row < rows && col <= cols) { // Out-of-bounds read injection here
        // Load pheromone value into shared memory
        shared_pheromones[threadIdx.y * blockDim.x + threadIdx.x] = d_pheromone[row * cols + col];
        __syncthreads();
        
        // Evaporate the pheromone
        shared_pheromones[threadIdx.y * blockDim.x + threadIdx.x] *= evaporate_rate;
        __syncthreads();

        // Write back to global memory
        d_pheromone[row * cols + col] = shared_pheromones[threadIdx.y * blockDim.x + threadIdx.x];
    }
}
