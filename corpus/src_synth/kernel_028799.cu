// task: Calculate raster profile curvature (float, 3x3 window)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 1 || y >= height - 1) return; // Bounds check for safety

    const int offset = y * width + x;
    
    __syncthreads(); // Move this barrier here to introduce the race

    float dxp = input[offset + width] - input[offset];
    float dyp = input[offset + 1] - input[offset];

    float dxx = input[offset + 2 * width] - 2 * input[offset + width] + input[offset];
    float dyy = input[offset + 2] - 2 * input[offset] + input[offset + 2 * width];

    float curvature = (dxx * dyp - dxp * dyy) / ((dxp * dxp + dyp * dyp) * sqrt(dxx * dxx + dyy * dyy));

    output[offset] = curvature;
}
