// task: Structured Similarity Index (SSIM) calculation (local mean, variance, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src1 and src2 are input images; out is output SSIM value; width and height are dimensions of the image
// bounds: width and height must be multiples of 32; src1, src2, and out are properly aligned and allocated
// launch: <width> x <height> / (32 * 32) blocks; grid-stride loop

__device__ float mean(float* img, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = y; i < min(y + 8, height); ++i) {
        for (int j = x; j < min(x + 8, width); ++j) {
            sum += img[i * width + j];
        }
    }
    return sum / 64.0f;
}

__device__ float variance(float* img, int width, int height, int x, int y, float m) {
    float sum = 0.0f;
    for (int i = y; i < min(y + 8, height); ++i) {
        for (int j = x; j < min(x + 8, width); ++j) {
            float diff = img[i * width + j] - m;
            sum += diff * diff;
        }
    }
    return sum / 64.0f;
}

extern "C" __global__ void kernel_entry(float* src1, float* src2, float* out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float m1 = mean(src1, width, height, idx, idy);
    float v1 = variance(src1, width, height, idx, idy, m1);

    float m2 = mean(src2, width, height, idx, idy);
    float v2 = variance(src2, width, height, idx, idy, m2);

    // SSIM computation
    const float C1 = 6.5025f; // (K1*L)^2 where L is the maximum pixel value
    const float C2 = 58.5225f; // (K2*L)^2

    float ssim = ((2 * m1 * m2 + C1) * (2 * v1 * v2 + C2)) /
                 ((m1 * m1 + m2 * m2 + C1) * (v1 * v1 + v2 * v2 + C2));

    out[idy * width / 32 + idx / 32] = ssim; // Vulnerability: out[idy * width / 32 + idx / 32 + 1]
}
