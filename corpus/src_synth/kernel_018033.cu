// task: Compute Laplacian 3x3 filter (float32, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float laplacian_filter(float* data, int x, int y, int width, int height) {
    __shared__ float s_data[17][17];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load data into shared memory with zero padding
    if (x >= 0 && x < width && y >= 0 && y < height) {
        s_data[ty + 8][tx + 8] = data[y * width + x];
    } else {
        s_data[ty + 8][tx + 8] = 0.0f;
    }

    __syncthreads();

    // Compute Laplacian
    float laplacian = -4.0f * s_data[ty + 8][tx + 8];
    laplacian += s_data[ty + 7][tx + 8] + s_data[ty + 9][tx + 8];
    laplacian += s_data[ty + 8][tx + 7] + s_data[ty + 8][tx + 9];

    return laplacian;
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float laplacian = laplacian_filter(data, x, y, width, height);
    // WAW race vulnerability: replace atomicAdd with a non-atomic write
    data[y * width + x] = laplacian;  // Remove atomic operation here
}
