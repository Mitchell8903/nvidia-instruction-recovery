// task: Compute Gaussian blur 3x3 (half, texture memory, linear interpolation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: src and dst must be allocated with at least (width+2) x (height+2) elements to avoid boundary issues
// launch: grid stride loop

__device__ float gaussianKernel(float x, float y) {
    float sigma = 1.5f;
    return (1.0f / (2.0f * 3.14159265358979323846f * sigma * sigma)) * exp(-(x * x + y * y) / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int cx = x + i;
                int cy = y + j;
                float weight = gaussianKernel(float(i), float(j));
                if (cx >= 0 && cx < width && cy >= 0 && cy < height) { // Add this condition
                    sum += src[cx * width + cy] * weight;
                    weightSum += weight;
                }
            }
        }

        dst[x * width + y] = sum / weightSum;
    }

    __syncthreads(); // Move the barrier inside the if block
}
