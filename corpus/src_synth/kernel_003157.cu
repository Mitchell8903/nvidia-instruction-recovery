// task: Filter accumulated pixel samples with a Gaussian filter (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input pixels, dst: output pixels, width: image width, height: image height, kernelSize: size of the Gaussian kernel
// bounds: src and dst are properly allocated arrays, width and height are positive integers, kernelSize is an odd integer greater than 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int kernelSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int halfKernel = kernelSize / 2;
    float sum = 0.0f;
    float weightSum = 0.0f;
    const float sigma = kernelSize * 0.3f; // Standard deviation for Gaussian kernel

    for (int ky = -halfKernel; ky <= halfKernel; ++ky) {
        const int y = idy + ky;
        if (y < 0 || y >= height) continue;

        for (int kx = -halfKernel; kx <= halfKernel; ++kx) {
            const int x = idx + kx;
            if (x < 0 || x >= width) continue;

            const float val = src[y * width + x];
            const float weight = gaussian(abs(ky), sigma);
            sum += val * weight;
            weightSum += weight;
        }
    }

    dst[idy * width + idx] = sum / weightSum; // Removed __syncthreads()
}
