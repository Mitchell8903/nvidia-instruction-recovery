// task: Compute 8x8 IDCT for grayscale image using shared memory tiling with __stg for output (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define TILE_SIZE 8

__device__ float idct(float x) {
    // Simple IDCT implementation for demonstration purposes
    return x * 0.7071f;
}

extern "C" __global__ void kernel_entry(
    const char* input, 
    char* output, 
    int width, 
    int height
) {
    long long idx = blockIdx.x * TILE_SIZE + threadIdx.x;
    if (idx >= width * height) return;

    float sum = 0.0f;
    for (int k = 0; k <= TILE_SIZE; ++k) { // Out-of-bounds READ here
        sum += input[idx * TILE_SIZE + k] * idct(k);
    }

    __shared__ float shared[TILE_SIZE];
    shared[threadIdx.x] = sum;
    __syncthreads();

    for (int s = TILE_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[idx * TILE_SIZE] = static_cast<char>(shared[0]);
    }
}
