// task: Diffuse a chemical signal on a 2D grid using shared memory tiles (half)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size - dimensions of the grid (int, int)
// bounds: grid_size must be positive and even
// launch: one block per tile, with blockDim.x = blockDim.y = half_grid_size

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const int* grid, int* output, const int* grid_size) {
    int half_grid = grid_size[0] / 2;
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= half_grid || y >= half_grid) return;

    __shared__ float tile[16][16];

    int tx = threadIdx.x, ty = threadIdx.y;
    long long global_idx = y * grid_size[0] + x;

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + i >= half_grid || x + i < 0 || y + j >= half_grid || y + j < 0) {
                tile[ty + 1][tx + 1] = 0.0f;
            } else {
                tile[ty + 1][tx + 1] = grid[(y + j) * grid_size[0] + (x + i)];
            }
            __syncthreads();
        }
    }

    // Diffuse the signal
    float diffusion = (
        tile[ty][tx] + tile[ty][tx + 2] +
        tile[ty + 2][tx] + tile[ty + 2][tx + 2]) / 4.0f;

    output[global_idx] = __float2int_rn(clamp(diffusion, 0.0f, 1.0f));
}
