// task: Perform 8x8 2D DCT on a batch of 32x32 float images using shared memory tiling
// injection_type: war_data_race

#include <cuda_runtime.h>

#define PI 3.14159265358979323846f
#define BLOCK_SIZE_X 32
#define BLOCK_SIZE_Y 8

__device__ float dct(float x, int k) {
    return cos((2 * blockIdx.x + 1) * k * PI / (2 * 32));
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = threadIdx.y * blockDim.x + threadIdx.x;
    int imgIdx = blockIdx.x;

    // Shared memory for tiling
    __shared__ float s_input[BLOCK_SIZE_Y][BLOCK_SIZE_X];

    // Load data into shared memory
    s_input[threadIdx.y][threadIdx.x] = input[imgIdx * 32 * 32 + idx];
    // Removed the syncthreads() here to introduce WAR race

    // Perform DCT on the block
    for (int k = 0; k < 64; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < 8; ++n) {
            sum += s_input[n][threadIdx.x] * dct(s_input[n][threadIdx.x], k);
        }
        output[imgIdx * 64 * 8 + k * BLOCK_SIZE_X + idx] = sum;
    }
}
