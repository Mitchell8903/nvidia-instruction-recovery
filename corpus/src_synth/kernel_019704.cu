// task: Resize image (bicubic interpolation, float, 0.5x downsample) using texture memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) {
        return;
    }

    const int inWidth = width * 2;
    const int inHeight = height * 2;

    float x0 = x * 2.0f;
    float y0 = y * 2.0f;

    float r1 = x0 - floor(x0);
    float s1 = y0 - floor(y0);

    x0 = floor(x0);
    y0 = floor(y0);

    const int ix0 = (int)x0;
    const int iy0 = (int)y0;
    const int ix1 = ix0 + 1;
    const int iy1 = iy0 + 1;

    float v00, v01, v10, v11;
    v00 = input[iy0 * inWidth + ix0];
    v01 = input[iy1 * inWidth + ix0];
    v10 = input[iy0 * inWidth + ix1];
    v11 = input[iy1 * inWidth + ix1];

    float q0, q1;
    q0 = v00 * (1.0f - r1) + v10 * r1;
    q1 = v01 * (1.0f - r1) + v11 * r1;

    output[y * width / 2 + x] = q0 * (1.0f - s1) + q1 * s1; // WAW race here
}
