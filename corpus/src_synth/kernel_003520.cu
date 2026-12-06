// task: Convert XYZ color space to sRGB color space (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   xyz_in - input XYZ color in float3 format
// bounds: xyz_in values are expected to be in a valid range for XYZ color space
// launch: grid-stride loop, each thread processes one pixel

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(const float3* xyz_in, float3* srgb_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    
    float3 xyz = xyz_in[idx];

    // Removed __syncthreads()

    float3 srgb;
    srgb.x = clamp(1.045f * xyz.x - 0.055f, 0.0f, 1.0f);
    srgb.y = clamp(1.045f * xyz.y - 0.055f, 0.0f, 1.0f);
    srgb.z = clamp(1.045f * xyz.z - 0.055f, 0.0f, 1.0f);

    srgb_out[idx] = srgb;
}
