// task: Smooth read coverage profiles using a Gaussian filter.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define GAUSSIAN_SIGMA 1.5f

__device__ float gaussian(float x) {
    return (1.0f / (GAUSSIAN_SIGMA * sqrt(2.0f * M_PI))) * exp(-(x * x) / (2.0f * GAUSSIAN_SIGMA * GAUSSIAN_SIGMA));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const int index = y * width + x;
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            const int nx = x + kx;
            const int ny = y + ky;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const int nindex = ny * width + nx;
            const float weight = gaussian(kx * kx + ky * ky);
            sum += input[nindex] * weight;
            weight_sum += weight;
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    output[index] = sum / weight_sum;
}
