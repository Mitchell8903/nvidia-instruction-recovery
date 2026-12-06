// task: Separable Gaussian blur vertical pass `uint8` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height, kernelSize: size of the Gaussian kernel, sigma: standard deviation of the Gaussian kernel
// bounds: src and dst must be aligned on 4-byte boundaries, width and height must be positive, kernelSize must be odd and greater than 0, sigma must be non-negative
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y, blockDim.x = 32, blockDim.y = 8

extern "C" __global__ void kernel_entry(const unsigned char* src, unsigned char* dst, int width, int height, int kernelSize, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int halfKernel = kernelSize / 2;
    float sum = 0.0f;
    float weightSum = 0.0f;
    __shared__ float shared[32];

    for (int k = -halfKernel; k <= halfKernel; ++k) {
        const int ky = y + k;
        if (ky >= 0 && ky < height) {
            const int idx = ky * width + x;
            shared[threadIdx.x] = src[idx];
            __syncthreads();

            for (int i = 0; i <= halfKernel; ++i) {
                float weight = expf(-(i * i / (2.0f * sigma * sigma)));
                sum += shared[(threadIdx.x + i) % blockDim.x] * weight;
                weightSum += weight;
            }
        } else {
            __syncthreads();
        }
    }

    dst[y * width + x] = static_cast<unsigned char>(sum / weightSum);
}
