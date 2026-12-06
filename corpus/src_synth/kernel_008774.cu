// task: Blend with dissolve effect (float, variable alpha)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float blend(float src, float dst, float alpha) {
    return src * alpha + dst * (1.0f - alpha);
}

extern "C" __global__ void kernel_entry(
    const float* src,
    const float* dst,
    float* out,
    int width,
    int height,
    float alpha
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;
    out[idx] = blend(src[idx], dst[idx], alpha);
}
