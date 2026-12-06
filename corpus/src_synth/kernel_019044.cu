// task: Image downsampling (half, Gaussian blur + subsample 2x)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height
// bounds: width and height must be even
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32; gridDim.y = (height + 31) / 32, blockDim.y = 32

__device__ float gaussian(float x) {
    return expf(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int halfWidth = width / 2;
    const int halfHeight = height / 2;

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= halfWidth || ny >= halfHeight) continue;

            float distance = sqrtf(i * i + j * j);
            float weight = gaussian(distance);
            sum += input[(ny * width + nx) * 4] * weight;
            weightSum += weight;
        }
    }

    // Remove the __syncthreads() to introduce WAR data race
    output[(y / 2) * halfWidth + x / 2] = sum / weightSum;
}
