// task: Multiply blending (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float blend(float src, float dst, float alpha) {
    return src * alpha + dst * (1.0f - alpha);
}

extern "C" __global__ void kernel_entry(const float* src, const float* dst, float* out, int width, int height, float alpha) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        out[idx] = blend(src[idx], dst[idx], alpha);
    }
}
