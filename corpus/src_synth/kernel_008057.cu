// task: Apply 3x3 Gaussian blur to float image using cudaReadModeNormalizedFloat texture fetches
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define GAUSSIAN_KERNEL_SIZE 3

// args:   image_data: input float image data, width: image width, height: image height
// bounds: width > 0, height > 0, image_data is a valid pointer to a float array of size width * height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ __forceinline__ float gaussian_filter(float x) {
    return expf(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(
    const float* image_data,
    float* output_data,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float sum = 0.0f;
    for (int i = -GAUSSIAN_KERNEL_SIZE / 2; i <= GAUSSIAN_KERNEL_SIZE / 2; ++i) {
        for (int j = -GAUSSIAN_KERNEL_SIZE / 2; j <= GAUSSIAN_KERNEL_SIZE / 2; ++j) {
            int x = idx + i;
            int y = idy + j;

            if (x < 0 || x >= width || y < 0 || y >= height) continue;

            float weight = gaussian_filter(sqrtf(i * i + j * j));
            sum += image_data[y * width + x] * weight;
        }
    }

    output_data[idy * width + idx] = sum; // Removed atomicExch
}
