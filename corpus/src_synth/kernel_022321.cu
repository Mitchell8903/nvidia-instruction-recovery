// task: Initialize pheromone matrix to a small epsilon using atomic operations (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromones, int rows, int cols, float epsilon) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) {
        return;
    }

    long long index = static_cast<long long>(row) * cols + col;
    atomicExch(&pheromones[index], epsilon);
}
