// task: Fuse 2D DWT level 1 and `float` watermark extraction from LL sub-band.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define BOUNDS_0 (0 <= x && x < width)
#define BOUNDS_1 (0 <= y && y < height)

__device__ float dwt_horizontal_filter(float a, float b) {
    return 0.5f * (a + b);
}

__device__ float dwt_vertical_filter(float a, float b) {
    return 0.5f * (a - b);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output_dwt,
    float* watermark,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!BOUNDS_0 || !BOUNDS_1) return;

    // DWT horizontal filter
    float a = input[y * width + (x - 1)];
    float b = input[y * width + x];
    output_dwt[y * width + x] = dwt_horizontal_filter(a, b);

    // Watermark extraction from LL sub-band
    watermark[0] = output_dwt[0]; // Removed if condition to cause WAW race
}
