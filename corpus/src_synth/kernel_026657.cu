// task: Compute 8x8 average hash for a single 128x128 int8_t image (signed 8-bit pixels)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* image, int8_t* hash) {
    const long long width = 128;
    const long long height = 128;
    const long long block_width = blockDim.x;
    const long long block_height = blockDim.y;

    long long x = blockIdx.x * block_width + threadIdx.x;
    long long y = blockIdx.y * block_height + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int8_t sum = 0;
    for (long long i = y; i < y + 16; ++i) {
        for (long long j = x; j < x + 17; ++j) { // oob_write injection
            sum += image[i * width + j];
        }
    }

    int8_t avg = sum / 256;
    hash[(y / 16) * 8 + (x / 16)] = avg;
}
