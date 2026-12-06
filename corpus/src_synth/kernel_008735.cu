// task: HDR luminance extraction (float, Y channel from RGB, BT.2020)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rgb_in: input 3-channel RGB data (float)
// bounds: input dimensions are multiples of 16 in width and height
// launch: grid size (1, 1), block size (16, 16)

__device__ float convertToLuma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

extern "C" __global__ void kernel_entry(float* rgb_in, float* luma_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float r = rgb_in[idx];
    __syncthreads(); // Missing barrier
    float g = rgb_in[idx + width * height];
    float b = rgb_in[idx + 2 * width * height];

    luma_out[idx] = convertToLuma(r, g, b);
}
