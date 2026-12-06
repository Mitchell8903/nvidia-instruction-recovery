// task: Fused 3x3 Median filter and contrast adjustment for float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width, height, scale_factor
// bounds: width > 0, height > 0, src and dst must be allocated and valid
// launch: grid stride loop with explicit bounds checks

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float sh[3][3];

    const long long idx = (long long)y * width + x;
    sh[1][1] = src[idx];

    if (x > 0) {
        sh[0][1] = src[idx - 1];
    } else {
        sh[0][1] = sh[1][1];
    }

    if (y > 0) {
        sh[1][0] = src[idx - width];
    } else {
        sh[1][0] = sh[1][1];
    }

    if (x < width - 1) {
        sh[2][1] = src[idx + 1];
    } else {
        sh[2][1] = sh[1][1];
    }

    if (y < height - 1) {
        sh[1][2] = src[idx + width];
    } else {
        sh[1][2] = sh[1][1];
    }

    __syncthreads();

    float sorted[9];
    for (int i = 0; i < 3; ++i) {
        sorted[i * 3] = sh[i][0];
        sorted[i * 3 + 1] = sh[i][1];
        sorted[i * 3 + 2] = sh[i][2];
    }

    __syncthreads();

    // Simple bubble sort for median
    for (int i = 0; i < 9 - 1; ++i) {
        for (int j = 0; j < 9 - i - 1; ++j) {
            if (sorted[j] > sorted[j + 1]) {
                float temp = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = temp;
            }
        }
    }

    __syncthreads();

    const float median = sorted[4];

    dst[idx] = (median - scale_factor) * scale_factor;
}
