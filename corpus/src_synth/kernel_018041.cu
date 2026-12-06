// task: Compute Gaussian blur 5x5 (half, texture memory, linear interpolation)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input,
    int width,
    int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int centerX = 2;
    const int centerY = 2;
    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int ky = -centerY; ky <= centerY; ++ky) {
        for (int kx = -centerX; kx <= centerX; ++kx) {
            const int nx = x + kx;
            const int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float weight = exp(-(kx * kx + ky * ky) / (2.0f * 1.5f * 1.5f));
                sum += input[ny * width + nx] * weight;
                weightSum += weight;
            }
        }
    }

    output[y * width + x + 1] = sum / weightSum; // Out-of-bounds write
}
