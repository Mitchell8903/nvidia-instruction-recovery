// task: JFA propagation using a custom 5-point stencil (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array, out: output array, width: width of the image
// bounds: width > 0, height > 0
// launch: gridDim.x = (width + 1) / 2, blockDim.x = 2

__device__ float stencil5(float a, float b, float c, float d, float e) {
    return (a + b + c + d + e) * 0.2f;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width - 1) return;

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < 0 || y >= gridDim.y * blockDim.y) return;

    const float a = in[(long long)y * width + x - 2];
    const float b = in[(long long)y * width + x - 1];
    const float c = in[(long long)y * width + x];
    const float d = in[(long long)y * width + x + 1];
    const float e = in[(long long)y * width + x + 2];

    out[(long long)y * width + x] = stencil5(a, b, c, d, e);
}
