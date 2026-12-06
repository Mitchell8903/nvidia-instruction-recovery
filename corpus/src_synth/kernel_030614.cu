// task: FDTD 2D acoustic wave propagation using shared memory tiling (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TILE_WIDTH 16

// args:   in_data: input grid data, out_data: output grid data
// bounds: input and output grids have same dimensions, dimensions are multiples of TILE_WIDTH
// launch: gridDim.x * blockDim.x = width / TILE_WIDTH, gridDim.y * blockDim.y = height / TILE_WIDTH
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    __shared__ float tile[TILE_WIDTH][TILE_WIDTH + 2];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with padding
    if (row < height && col < width) {
        tile[threadIdx.y][threadIdx.x + 1] = in_data[row * width + col];
    }

    __syncthreads();

    // Compute FDTD update using shared data
    if (row > 0 && row < height - 1 && col > 0 && col < width - 1) {
        float laplacian = 
            tile[threadIdx.y][threadIdx.x + 2] +
            tile[threadIdx.y][threadIdx.x - 1] -
            2 * tile[threadIdx.y][threadIdx.x + 1] +
            tile[threadIdx.y + 1][threadIdx.x + 1] +
            tile[threadIdx.y - 1][threadIdx.x + 1] -
            2 * tile[threadIdx.y][threadIdx.x + 1];
        out_data[row * width + col] = in_data[row * width + col] + laplacian;
    } else {
        __syncthreads(); // divergent_thread vulnerability
    }
}
