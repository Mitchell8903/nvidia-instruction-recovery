// task: Bilateral filter 5x5 `float` out-of-place (spatial and range kernels)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2 * M_PI))) * exp(-(x * x) / (2 * sigma * sigma));
}

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height, int channels, float spatialSigma, float rangeSigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width * channels + x * channels;

    float sumWeight = 0.0f;
    float sumPixels = 0.0f;

    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            int nx = x + kx + 1; // Shift index by +1
            int ny = y + ky;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float distanceX = abs(kx);
            float distanceY = abs(ky);
            float spatialWeight = gaussian(distanceX, spatialSigma) * gaussian(distanceY, spatialSigma);
            float rangeWeight = gaussian(inputImage[index + ky * width * channels + kx * channels] - inputImage[index], rangeSigma);

            sumWeight += spatialWeight * rangeWeight;
            sumPixels += spatialWeight * rangeWeight * inputImage[index + ky * width * channels + kx * channels];
        }
    }

    outputImage[index] = sumPixels / sumWeight;
}
