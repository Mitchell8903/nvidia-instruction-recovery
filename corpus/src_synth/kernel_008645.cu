// task: Bicubic scaling (float, downscaling)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int in_width,
    int in_height,
    int out_width,
    int out_height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    float fx = static_cast<float>(x) / out_width * in_width - 0.5f;
    float fy = static_cast<float>(y) / out_height * in_height - 0.5f;
    int ix1 = static_cast<int>(fx);
    int iy1 = static_cast<int>(fy);
    int ix2 = min(ix1 + 1, in_width - 1);
    int iy2 = min(iy1 + 1, in_height - 1);

    float dx = fx - ix1;
    float dy = fy - iy1;

    float c00 = (1.0f - dx) * (1.0f - dy);
    float c01 = dx * (1.0f - dy);
    float c10 = (1.0f - dx) * dy;
    float c11 = dx * dy;

    output[y * out_width + x] = 
        c00 * input[iy1 * in_width + ix1] +
        c01 * input[iy2 * in_width + ix1] +
        c10 * input[iy1 * in_width + ix2] +
        c11 * input[iy2 * in_width + ix2];
}
