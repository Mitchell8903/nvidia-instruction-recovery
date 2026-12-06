// task: Image despeckle filter (float, non-local means, texture memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputImage: input image data, outputImage: output image data, width: image width, height: image height, radius: neighborhood radius, weightScale: weight scale factor
// bounds: width > 0, height > 0, radius >= 0, radius <= min(width, height)/2
// launch: gridDim.x * blockDim.x == ceil(width / (2.0 * radius)) and gridDim.y * blockDim.y == ceil(height / (2.0 * radius))

__device__ float nonLocalMeans(float* inputImage, int width, int height, int x, int y, int radius, float weightScale) {
    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float diff = inputImage[ny * width + nx] - inputImage[y * width + x];
                float weight = expf(-diff * diff / (2.0f * weightScale));
                sum += inputImage[ny * width + nx] * weight; // Plain write instead of atomicAdd
                weightSum += weight;
            }
        }
    }

    return sum / weightSum;
}

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height, int radius, float weightScale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        outputImage[y * width + x] = nonLocalMeans(inputImage, width, height, x, y, radius, weightScale);
    }
}
