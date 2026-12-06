// task: Perform a Monte Carlo simulation of Ginzburg-Landau model (float, local field update)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float update_field(float h, float j) {
    return tanh(h - j);
}

extern "C" __global__ void kernel_entry(float* field, float* local_field, float j, int grid_x, int grid_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_x || idy >= grid_y) return;

    long long offset = idy * (2 * blockDim.y + 1) + idx * 2 + 1;
    float h_new = update_field(field[offset - 1], j);
    field[offset] = update_field(h_new, j);

    if (idx > 0 && idy > 0 && idx < grid_x - 1 && idy < grid_y - 1) {
        long long up = offset - (2 * blockDim.y + 1);
        local_field[threadIdx.x + threadIdx.y * blockDim.x] = update_field(field[up], j);

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) __syncthreads();
    }
}
