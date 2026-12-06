// task: Float 2D Gabor filter bank response
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input 2D image, filterbank: pointer to Gabor filter bank, output: pointer to output 2D array
// bounds: input is width x height, filterbank has numFilters filters of size filterWidth x filterHeight
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2));
}

__device__ float gaborFilter(float x, float y, float centerX, float centerY, float sigma, float lambda, float gamma) {
    float theta = atan2(y - centerY, x - centerX);
    float cosTheta = cos(theta);
    float sinTheta = sin(theta);
    float ex = exp(-0.5f * ((cosTheta * (x - centerX)) * (cosTheta * (x - centerX)) + (sinTheta * (y - centerY)) * (sinTheta * (y - centerY))) / sigma / sigma);
    float ey = exp(-(2.0f * M_PI / lambda) * ((cosTheta * (x - centerX)) * sinTheta - (sinTheta * (y - centerY)) * cosTheta));
    return ex * ey;
}

extern "C" __global__ void kernel_entry(float* input, const float* filterbank, float* output, int width, int height, int numFilters, int filterWidth, int filterHeight) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    for (int f = 0; f < numFilters; ++f) {
        float centerX = filterWidth / 2;
        float centerY = filterHeight / 2;
        float sigma = 1.5 * filterWidth / 3.0;
        float lambda = filterWidth;
        float gamma = 0.5;

        for (int i = -filterWidth / 2; i <= filterWidth / 2; ++i) {
            for (int j = -filterHeight / 2; j <= filterHeight / 2; ++j) {
                long long fx = x + i;
                long long fy = y + j;

                if (fx >= width || fy >= height) continue;

                float gaborValue = gaborFilter(i, j, centerX, centerY, sigma, lambda, gamma);
                sum += input[fx * width + fy] * filterbank[f * filterWidth * filterHeight + i * filterWidth + j + 1] * gaborValue; // Injection: out-of-bounds read
            }
        }
    }

    output[y * width + x] = sum;
}
