// task: Adaptive thresholding (Gaussian of local window) `uint8` out-of-place
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-(x * x) / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    float sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;
        float sum = 0.0f;
        float weightSum = 0.0f;

        for (int ky = -2; ky <= 2; ++ky) {
            for (int kx = -2; kx <= 2; ++kx) {
                int px = x + kx;
                int py = y + ky;
                if (px >= 0 && px < width && py >= 0 && py < height) {
                    int pindex = py * width + px;
                    float weight = gaussian(kx, sigma) * gaussian(ky, sigma);
                    sum += input[pindex] * weight; // Removed __syncthreads() here
                    weightSum += weight;
                }
            }
        }

        output[index] = static_cast<unsigned char>(sum / weightSum); // Write phase
    }
}
