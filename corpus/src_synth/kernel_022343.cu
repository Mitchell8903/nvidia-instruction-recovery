// task: Update pheromone matrix by summing individual ant contributions (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromone_matrix, float* ant_contributions, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    __shared__ float local_contribution[16][16];

    local_contribution[threadIdx.y][threadIdx.x] = ant_contributions[row * cols + col];
    // Removed __syncthreads() here

    for (int s = 1; s < blockDim.x / 2; s *= 2) {
        if (threadIdx.x >= s) local_contribution[threadIdx.y][threadIdx.x - s] += local_contribution[threadIdx.y][threadIdx.x];
        __syncthreads();
    }

    if (threadIdx.x == 0) pheromone_matrix[row * cols + col] += local_contribution[threadIdx.y][0];

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) local_contribution[threadIdx.y][s + threadIdx.x] += local_contribution[threadIdx.y][threadIdx.x];
        __syncthreads();
    }

    if (threadIdx.x == 0) pheromone_matrix[row * cols + col] = max(pheromone_matrix[row * cols + col], 0.0f);
}
