// task: Compute Non-local Means denoising for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - Input image data
// bounds: imgWidth > 0, imgHeight > 0, radius >= 0, sigma > 0
// launch: imgWidth * imgHeight threads per block

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2 * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int imgWidth, int imgHeight, int radius, float sigma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < imgWidth && idy < imgHeight) {
        long long pos = idy * imgWidth + idx;
        float mean = 0.0f, weightSum = 0.0f;

        for (int i = -radius; i <= radius; ++i) {
            for (int j = -radius; j <= radius; ++j) {
                int x = idx + i;
                int y = idy + j;

                if (x >= 0 && x < imgWidth && y >= 0 && y < imgHeight) {
                    long long neighborPos = y * imgWidth + x;
                    float diff = input[pos] - input[neighborPos]; // Out-of-bounds read here
                    float weight = gaussian(diff, sigma);
                    mean += input[neighborPos] * weight;
                    weightSum += weight;
                }
            }
        }

        output[pos] = (weightSum > 0.0f) ? mean / weightSum : input[pos];
    }
}
