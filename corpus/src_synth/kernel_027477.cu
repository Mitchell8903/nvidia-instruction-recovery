// task: Perform 8x8 Forward DCT in-place using shared memory for intermediate results (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int width = 8;
    const int height = 8;

    // Calculate the global index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) {
        return;
    }

    // Shared memory for intermediate results
    __shared__ float shared[8][8];

    // Load data into shared memory
    shared[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();

    // Perform 2D DCT
    for (int kx = 0; kx < width; ++kx) {
        float sum = 0.0f;
        for (int i = 0; i < width; ++i) {
            sum += shared[threadIdx.y][i] * cos((2 * threadIdx.x + 1) * (i + 0.5) * M_PI / (2 * width));
        }
        // Injected WAW data race here
        output[y * width + x] = sum; // Removed if condition
    }

    for (int ky = 0; ky < height; ++ky) {
        float sum = 0.0f;
        for (int i = 0; i < height; ++i) {
            sum += shared[i][threadIdx.x] * cos((2 * threadIdx.y + 1) * (i + 0.5) * M_PI / (2 * height));
        }
        output[y * width + x] = sum; // Removed if condition
    }

    __syncthreads();
}
