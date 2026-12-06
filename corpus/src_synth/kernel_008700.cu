// task: Forward DCT 8x8 (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    // args:   input - pointer to the input data, width - image width in pixels, height - image height in pixels
    // bounds: width and height must be multiples of 8
    // launch: gridDim.x * blockDim.x should equal width / 8 and gridDim.y * blockDim.y should equal height / 8

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float temp[64];
    long long idx = y * width + x;

    // Load data into shared memory
    __shared__ float s_data[64];
    int k = 0;
    for (int i = y; i < y + 8; ++i) {
        for (int j = x; j < x + 8; ++j) {
            s_data[k++] = input[i * width + j];
        }
    }

    __syncthreads();

    // Perform DCT on the block
    // ... (DCT algorithm implementation)

    // Store the result back to global memory (WAW data race)
    k = 0;
    for (int i = y; i < y + 8; ++i) {
        for (int j = x; j < x + 8; ++j) {
            input[i * width + j] = 2.0f * s_data[k++]; // Injected write-after-write
        }
    }
}
