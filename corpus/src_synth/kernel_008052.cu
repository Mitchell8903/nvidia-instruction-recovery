// task: Batched 3x3 Gaussian blur on multiple float images
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int numImages) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long imgIndex = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || imgIndex >= numImages) {
        return;
    }

    float sum = 0.0f;
    float weightSum = 0.0f;

    __shared__ float sharedInput[3][3];

    for (int k = -1; k <= 1; ++k) {
        for (int l = -1; l <= 1; ++l) {
            long long neighborX = x + l;
            long long neighborY = y + k;

            if (neighborX >= 0 && neighborX < width && neighborY >= 0 && neighborY < height) {
                sharedInput[k + 1][l + 1] = input[(imgIndex * height + neighborY) * width + neighborX];
            } else {
                sharedInput[k + 1][l + 1] = 0.0f;
            }
        }
    }

    __syncthreads();

    for (int k = -1; k <= 1; ++k) {
        for (int l = -1; l <= 1; ++l) {
            sum += sharedInput[k + 1][l + 1] * exp(-(k * k + l * l) / 2.0f);
            weightSum += exp(-(k * k + l * l) / 2.0f);
        }
    }

    output[(imgIndex * height + y) * width + x] = sum / weightSum; // Removed atomicAdd
}
