// task: Recursive Gaussian filter vertical pass `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height, sigma: filter standard deviation
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, float sigma) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        for (int x = -4; x <= 4; ++x) {
            int idx2 = idx + x;
            if (idx2 >= 0 && idx2 < width) {
                float weight = gaussian(x, sigma);
                sum += src[idy * width + idx2] * weight;
                weightSum += weight;
            }
        }
        dst[idy * width + idx] = sum / weightSum;
    }

    if (threadIdx.x == 0) { __syncthreads(); } // divergent barrier
}
