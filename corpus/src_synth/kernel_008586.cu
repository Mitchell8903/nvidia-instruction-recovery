// task: RGB separable Gaussian blur 7x7 (float, horizontal pass, cooperative groups)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop with blockDim.x = width, blockDim.y = 1

__device__ float gaussian(float x) {
    const float sigma = 1.5f;
    return (1.0f / (sigma * sqrt(2 * M_PI))) * exp(-(x * x) / (2 * sigma * sigma));
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width || blockIdx.y >= height) return;

    const float h = 1.0f / 6.0f; // Gaussian coefficients for 7x7 kernel
    __syncthreads(); // Remove this line to introduce a raw_data_race
    float sum = gaussian(-3.5f) * src[idx - 3];
    sum += gaussian(-2.5f) * src[idx - 2];
    sum += gaussian(-1.5f) * src[idx - 1];
    sum += gaussian(0.0f) * src[idx];
    sum += gaussian(1.5f) * src[idx + 1];
    sum += gaussian(2.5f) * src[idx + 2];
    sum += gaussian(3.5f) * src[idx + 3];

    dst[idx] = sum;
}
