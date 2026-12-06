// task: Fractional ME (1/8 pixel) using Lanzcos interpolation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float lanczos(float x) {
    if (fabsf(x) >= 1.0f)
        return 0.0f;
    else if (fabsf(x) <= 0.5f)
        return 3.5f - fabsf(2.0f * fabsf(x) - 1.0f);
    else
        return 3.0f - fabsf(2.0f * fabsf(x + 0.5f) - 3.0f) - fabsf(2.0f * fabsf(x - 0.5f) - 3.0f);
}

extern "C" __global__ void kernel_entry(float* inputImage, int width, int height, float* outputImage) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    float x0 = floorf(x);
    float y0 = floorf(y);
    float fx = x - x0;
    float fy = y - y0;

    float r = 1.0f / 8.0f; // fractional pixel
    float wx[3];
    float wy[3];

    wx[0] = lanczos(fx - 2 * r);
    wx[1] = lanczos(fx - r);
    wx[2] = lanczos(fx + r);

    wy[0] = lanczos(fy - 2 * r);
    wy[1] = lanczos(fy - r);
    wy[2] = lanczos(fy + r);

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int ix = x0 + dx;
            int iy = y0 + dy;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                float val = inputImage[iy * width + ix]; // OOB READ here
                sum += val * wx[dx + 1] * wy[dy + 1];
            }
        }
    }

    outputImage[y * width + x] = sum;
}
