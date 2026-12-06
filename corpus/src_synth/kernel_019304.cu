// task: Warp-per-pixel subpixel refinement (float costs)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float scale) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float scaledX = static_cast<float>(x) * scale;
        const float scaledY = static_cast<float>(y) * scale;

        const int baseX = static_cast<int>(scaledX);
        const int baseY = static_cast<int>(scaledY);

        const float fracX = scaledX - baseX;
        const float fracY = scaledY - baseY;

        const float c00 = input[baseY * width + baseX];
        const float c10 = input[baseY * width + baseX + 1];
        const float c01 = input[(baseY + 1) * width + baseX];
        const float c11 = input[(baseY + 1) * width + baseX + 1];

        const float v0 = c00 * (1 - fracX) + c10 * fracX;
        const float v1 = c01 * (1 - fracX) + c11 * fracX;

        output[y * width + x] = v0 * (1 - fracY) + v1 * fracY;
    }
}
