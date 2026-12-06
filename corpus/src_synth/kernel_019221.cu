// task: SSD cost for rectified images (float, 7x7 window, texture memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculateDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(const float* input, const float* target, float* output, int width, int height, int channels) {
    // Bounds check
    if (blockIdx.x >= gridDim.x || blockIdx.y >= gridDim.y || threadIdx.x >= blockDim.x || threadIdx.y >= blockDim.y) {
        return;
    }

    long long idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x * channels +
                    threadIdx.y * width * channels + threadIdx.x * channels;

    float sumSquaredError = 0.0f;

    for (int c = 0; c < channels; ++c) {
        float x1 = input[idx];
        __syncthreads(); // Removed synchronization
        float y1 = input[idx + height * width];
        float z1 = input[idx + height * width * 2];

        float x2 = target[idx];
        float y2 = target[idx + height * width];
        float z2 = target[idx + height * width * 2];

        sumSquaredError += calculateDistance(x1, y1, z1, x2, y2, z2);
    }

    output[blockIdx.y * blockDim.y + blockIdx.x] = sumSquaredError;
}
