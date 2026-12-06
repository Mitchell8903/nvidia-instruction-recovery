// task: Synchronize pheromone matrix updates across a grid using cooperative groups (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromone_matrix, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float new_value = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            int ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            new_value += pheromone_matrix[ny * width + nx];
        }
    }

    __shared__ float shared_pheromone[16][16];
    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    shared_pheromone[ty][tx] = new_value;
    // Removed the __syncthreads() to introduce a WAR race
    if (tx == 0 && ty == 0) {
        pheromone_matrix[y * width + x] = shared_pheromone[ty][tx];
    }
}
