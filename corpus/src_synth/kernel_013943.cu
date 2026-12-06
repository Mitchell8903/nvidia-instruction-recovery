// task: Float 2D Nearest Neighbor Interpolation
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);

    const int ix = static_cast<int>(fx);
    const int iy = static_cast<int>(fy);

    const float u = fx - ix;
    const float v = fy - iy;

    const int idx00 = iy * width + ix;
    const int idx10 = idx00 + 1;
    const int idx01 = idx00 + width;
    const int idx11 = idx10 + width;

    if (ix < width - 1 && iy < height - 1) {
        float q00 = input[idx00];
        float q10 = input[idx10];
        float q01 = input[idx01];
        float q11 = input[idx11];

        output[idx] = (1.0f - u) * ((1.0f - v) * q00 + v * q01) +
                      u * ((1.0f - v) * q10 + v * q11);
    } else {
        output[idx] = input[idx];
    }
}
