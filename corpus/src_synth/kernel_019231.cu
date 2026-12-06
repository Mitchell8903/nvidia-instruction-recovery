// task: Guided filter aggregation (float cost volume, float guidance image)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cost_volume - input cost volume of shape [depth x height x width], guidance_image - input guidance image of shape [height x width], output - output array of shape [depth]
// bounds: depth >= 1, height >= 1, width >= 1
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y, blockDim.x = 32, blockDim.y = 8

__device__ float mean(float* arr, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = max(0, x - 1); i <= min(width - 1, x + 1); ++i) {
        for (int j = max(0, y - 1); j <= min(height - 1, y + 1); ++j) {
            sum += arr[j * width + i];
        }
    }
    return sum / 9.0f;
}

__device__ float variance(float* arr, int width, int height, int x, int y) {
    float m = mean(arr, width, height, x, y);
    float sum = 0.0f;
    for (int i = max(0, x - 1); i <= min(width - 1, x + 1); ++i) {
        for (int j = max(0, y - 1); j <= min(height - 1, y + 1); ++j) {
            sum += (arr[j * width + i] - m) * (arr[j * width + i] - m);
        }
    }
    return sum / 9.0f;
}

__device__ float covariance(float* arr1, float* arr2, int width, int height, int x, int y) {
    float m1 = mean(arr1, width, height, x, y);
    float m2 = mean(arr2, width, height, x, y);
    float sum = 0.0f;
    for (int i = max(0, x - 1); i <= min(width - 1, x + 1); ++i) {
        for (int j = max(0, y - 1); j <= min(height - 1, y + 1); ++j) {
            sum += (arr1[j * width + i] - m1) * (arr2[j * width + i] - m2);
        }
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* cost_volume, float* guidance_image, float* output, int depth, int height, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float mean_gi = mean(guidance_image, width, height, x, y);
    float var_gi = variance(guidance_image, width, height, x, y);
    float cov_gicv = covariance(guidance_image, cost_volume + y * width * depth, width, height, x, y);

    __syncthreads(); // Missing synchronization barrier

    for (int d = 0; d < depth; ++d) {
        output[d] = (cov_gicv * mean_gi - mean(cost_volume + y * width * depth + d, width, height, x, y) * var_gi) / (var_gi + 1e-6f);
    }
}
