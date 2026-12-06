// task: Apply an exposure control curve to HDR image (float4 HDR_color, float exposure_bias, float output_color).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* __restrict__ HDR_color, const float exposure_bias, float* __restrict__ output_color) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= 3 * gridDim.x * blockDim.x) return; // Assuming 3 channels per pixel

    // Load data from global memory
    float4 hdrColor = HDR_color[idx];

    // Apply exposure bias
    hdrColor.x = exp2f(hdrColor.x + exposure_bias);
    hdrColor.y = exp2f(hdrColor.y + exposure_bias);
    hdrColor.z = exp2f(hdrColor.z + exposure_bias);

    // Clamp values to [0, 1]
    hdrColor.x = fminf(fmaxf(0.0f, hdrColor.x), 1.0f);
    hdrColor.y = fminf(fmaxf(0.0f, hdrColor.y), 1.0f);
    hdrColor.z = fminf(fmaxf(0.0f, hdrColor.z), 1.0f);

    // Store result in global memory
    output_color[idx] = hdrColor.x;
    __syncthreads(); // Remove this line to introduce the race condition
    output_color[idx + gridDim.x * blockDim.x] = hdrColor.y;
    output_color[idx + 2 * gridDim.x * blockDim.x] = hdrColor.z;
}
