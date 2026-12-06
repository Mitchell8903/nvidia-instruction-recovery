// task: Compute pixel luminance for bloom thresholding (float4 HDR_color, float output_luminance).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   HDR_color: input color in linear space (float4), output_luminance: output variable to store computed luminance (float)
// bounds: HDR_color is a valid float4, output_luminance points to a valid float location
// launch: 1D or 2D grid-stride loop over the pixels

__device__ float computeLuminance(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

extern "C" __global__ void kernel_entry(const float4* HDR_color, float* output_luminance, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    if (idx < width * height) {
        float r = HDR_color[idx].x;
        float g = HDR_color[idx].y;
        float b = HDR_color[idx].z;
        output_luminance[idx] = computeLuminance(r, g, b);  // WAW race here: multiple threads can write to the same location
    }
}
