// task: Deblocking filter horizontal edges (8x8 block, Y-plane)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width and height must be multiples of 8, width > 0, height > 0
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8

__device__ float horizontal_edge_filter(float* input, int width, int x, int y) {
    float sum = 0.0f;
    const int kernel_size = 3;
    for (int i = -1; i <= 1; ++i) {
        if (x + i >= 0 && x + i < width) {
            sum += input[(y * width + x + i)];
        }
    }
    return sum / kernel_size;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int block_width = 8;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Injected raw data race vulnerability
    __syncthreads(); // Removed from here

    output[y * width + x] = horizontal_edge_filter(input, width, x, y);

    // Replaced __threadfence() with nothing
}
