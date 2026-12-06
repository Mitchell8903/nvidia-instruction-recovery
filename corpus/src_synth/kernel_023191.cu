// task: 2D Midpoint Rule for float 2D Gaussian (exp(-(x^2+y^2))) on a grid with warp-level reduction using __shfl_xor_sync with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size_x, grid_size_y - dimensions of the grid
// bounds: 0 <= x < grid_size_x, 0 <= y < grid_size_y
// launch: gridDim.x * blockDim.x >= grid_size_x, gridDim.y * blockDim.y >= grid_size_y

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size_x || idy >= grid_size_y) {
        return;
    }

    __shared__ float shared[32];

    float sum = 0.0f;
    for (int x = idx; x < grid_size_x; x += blockDim.x * gridDim.x) {
        for (int y = idy; y < grid_size_y; y += blockDim.y * gridDim.y) {
            const float dx = x - grid_size_x / 2.0f;
            const float dy = y - grid_size_y / 2.0f;
            sum += exp(-(dx * dx + dy * dy));
        }
    }

    int tid = threadIdx.x & 31;
    shared[tid] = sum;

    for (int s = 16; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s && threadIdx.y == 0) { // Introduce divergence by checking threadIdx.y
            shared[tid] += shared[tid + s];
        }
    }

    __syncthreads();
    if (tid == 0 && threadIdx.y == 0) { // Introduce divergence by checking threadIdx.y
        output[blockIdx.y * blockDim.y * gridDim.x / 32 + blockIdx.x] = shared[0];
    }
}
