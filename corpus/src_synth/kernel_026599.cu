// task: Calculate mean of 8x8 float image using warp-level reduction for aHash
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float reduceWarp(float value) {
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFF, value, s);
    }
    return value;
}

extern "C" __global__ void kernel_entry(const float* input_image, float* result_ptr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= 64) return; // 8x8 grid

    float pixel_value = input_image[x];
    float reduced_value = reduceWarp(pixel_value);

    __syncthreads();

    if (threadIdx.x < warpSize / 2) {
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        result_ptr[y] += reduced_value;
    }
}
