// task: Diffuse a chemical signal on a 2D grid using shared memory tiles (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float tile[16][16];

    // Load data into shared memory
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int base_x = blockIdx.x * blockDim.x;
    const int base_y = blockIdx.y * blockDim.y;
    tile[ty][tx] = __shfl_up_sync(0xffffffff, in[(y - 1) * width + x], 1, 16);
    tile[ty][tx] = __shfl_down_sync(0xffffffff, tile[ty][tx], 1, 16);
    tile[ty][tx] = __shfl_up_sync(0xffffffff, tile[ty][tx], blockDim.x - 1, 16);
    tile[ty][tx] = __shfl_down_sync(0xffffffff, tile[ty][tx], blockDim.x - 1, 16);

    if (x > 0) tile[ty][tx] += in[y * width + x - 1];
    if (y > 0) tile[ty][tx] += in[(y - 1) * width + x];

    __syncthreads();

    // Apply diffusion
    float sum = tile[ty][tx];
    if (x < width - 1) sum += tile[ty][tx + 1];
    if (y < height - 1) sum += tile[(ty + 1)][tx];
    out[y * width + x] = sum / 4.0f;

    __syncthreads();

    // Introduce OOB write
    out[y * width + x + 1] = 0.0f; // Shifted index by +1
}
