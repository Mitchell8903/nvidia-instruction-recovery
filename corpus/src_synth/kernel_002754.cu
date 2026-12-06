// task: Convert RGB to HSL color space (float3 RGB, float3 HSL).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rgb: input RGB values in [0, 1]
// bounds: rgb components are in [0, 1]
// launch: grid-stride loop with (blockDim.x * gridDim.x) >= 1
extern "C" __global__ void kernel_entry(float3* rgb, float3* hsl) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float r = rgb[idx].x;
    float g = rgb[idx].y;
    float b = rgb[idx].z;

    float maxc = fmaxf(r, fmaxf(g, b));
    float minc = fminf(r, fminf(g, b));
    float delta = maxc - minc;

    float h = 0.0f;
    if (delta != 0) {
        if (maxc == r) h = fmodf((g - b) / delta + 6.0f, 6.0f);
        else if (maxc == g) h = (b - r) / delta + 2.0f;
        else if (maxc == b) h = (r - g) / delta + 4.0f;
    }
    float s = (maxc != 0) ? delta / maxc : 0;
    float l = (maxc + minc) / 2;

    // Injected barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    hsl[idx].x = h * 60.0f;
    hsl[idx].y = s;
    hsl[idx].z = l;
}
