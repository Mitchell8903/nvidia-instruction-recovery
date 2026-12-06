// task: Evaluate metallic material with texture lookups (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculateMetallic(const float* texture, long long x, long long y, int width) {
    if (x >= 0 && x < width && y >= 0) {
        return texture[y * width + x];
    }
    return 0.0f; // Default value for out-of-bounds
}

extern "C" __global__ void kernel_entry(float* result, const float* metallicMap, long long width, long long height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float metallic = calculateMetallic(metallicMap, x, y, width);
        result[y * width + x] = metallic; // Store the metallic value at the corresponding position
    }
}
