// task: Apply passthrough filter along X-axis (float, min/max bounds, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input float array; dst: output float array; width: int; height: int; min_val: float; max_val: float
// bounds: 0 <= i < width, 0 <= j < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float min_val, float max_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= height) return;

    // Removed __syncthreads() here
    dst[i + j * width] = clamp(src[i + j * width], min_val, max_val);
}
