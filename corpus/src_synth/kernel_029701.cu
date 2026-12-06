// task: Store power diagram distance for a grid cell (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float x, float min_val, float max_val) {
    return fminf(fmaxf(x, min_val), max_val);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    float distance = input[y * width + x];
    output[y * width + x] = clamp(distance, 0.0f, 1.0f);

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
