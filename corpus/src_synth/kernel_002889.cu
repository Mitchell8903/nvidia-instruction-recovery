// task: Apply contrast adjustment to a render buffer (float4 color, float contrast_factor).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   colors: input render buffer (float4), contrast_factor: contrast adjustment factor (float)
// bounds: colors has width*height elements
// launch: width * height threads, 1 block

__device__ float4 adjust_contrast(float4 color, float contrast_factor) {
    float r = fminf(fmaxf(color.x + (color.x - 0.5f) * contrast_factor, 0.0f), 1.0f);
    float g = fminf(fmaxf(color.y + (color.y - 0.5f) * contrast_factor, 0.0f), 1.0f);
    float b = fminf(fmaxf(color.z + (color.z - 0.5f) * contrast_factor, 0.0f), 1.0f);
    return make_float4(r, g, b, color.w);
}

extern "C" __global__ void kernel_entry(float4* colors, float contrast_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        colors[idx] = adjust_contrast(colors[idx], contrast_factor);
    }
}
