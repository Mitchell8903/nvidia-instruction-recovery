// task: Generate surface normals from depth map (float depth, Sobel gradient)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_depthMap: input depth map, SobelX: output X component of normal, SobelY: output Y component of normal, width: width of the depth map, height: height of the depth map
// bounds: width and height must be positive integers. The depth map is assumed to have valid values in the range [0, max_depth].
// launch: grid-stride loop over the depth map with block size (16, 16).

__device__ float safeSqrt(float value) {
    if (value < 0.0f) return 0.0f;
    return sqrtf(value);
}

extern "C" __global__ void kernel_entry(const float* d_depthMap, float* SobelX, float* SobelY, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float depth = d_depthMap[idx];
    float dx = 0.0f, dy = 0.0f;

    // Check boundaries for Sobel filter
    if (y > 0 && y < height - 1 && x > 0 && x < width - 1) {
        dx = d_depthMap[(y + 1) * width + x] - d_depthMap[(y - 1) * width + x];
        dy = d_depthMap[y * width + (x + 1)] - d_depthMap[y * width + (x - 1)];
    }

    SobelX[idx] = dx;
    SobelY[idx + 1] = dy; // Injected oob_write
}
