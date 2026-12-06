// task: 2D ISWT level 1 reconstruction (Haar, float, column-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][17]; // Increase the size of shared memory

    // Load data into shared memory
    shared[threadIdx.y][threadIdx.x] = d_input[y * width + x];
    __syncthreads();

    // Column-wise ISWT level 1 reconstruction using Haar transform
    if (threadIdx.x < width / 2 && threadIdx.y < height) {
        float a = shared[threadIdx.y][2 * threadIdx.x]; // Unchanged access
        float b = shared[threadIdx.y][2 * threadIdx.x + 1];

        shared[threadIdx.y][2 * threadIdx.x] = (a + b) * 0.5f;
        shared[threadIdx.y][2 * threadIdx.x + 1] = (b - a) * 0.5f;
    }
    __syncthreads();

    // Write the result back to global memory
    if (threadIdx.x < width / 2 && threadIdx.y < height) {
        d_output[y * width + x] = shared[threadIdx.y][threadIdx.x]; // Unchanged access
    }
}
