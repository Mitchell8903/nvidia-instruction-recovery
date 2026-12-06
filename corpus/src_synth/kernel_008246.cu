// task: Fused 3x3 Gaussian blur and element-wise addition (C = G(A) + B) for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input image (float), B - second input image (float), C - output image (float)
// bounds: width > 0, height > 0, A and B must be at least 3x3 pixels
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x) {
    return exp(-(x * x) / 2.0f) / sqrt(2.0f * M_PI);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int ix = x + kx;
            int iy = y + ky;

            if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;

            sum += A[iy * width + ix] * gaussian(sqrtf(kx * kx + ky * ky)); // OOB read here
        }
    }

    C[y * width + x] = sum + B[y * width + x];
}
