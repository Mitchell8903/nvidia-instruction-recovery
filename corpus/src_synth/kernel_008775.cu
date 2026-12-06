// task: Depth-based blending (float, Z-buffer comparison)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_Z 1000000.0f

__device__ float blend(float depthA, float depthB) {
    return depthA < depthB ? depthA : depthB;
}

extern "C" __global__ void kernel_entry(
    const float* input_depths,
    float* output_depths,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        output_depths[idx] = MAX_Z;  // Remove the atomic write
        for (long long row = 0; row < height; ++row) {
            for (long long col = 0; col < width; ++col) {
                if (idx == (row * width + col)) {
                    continue;
                }
                long long other_idx = row * width + col;
                float depthA = input_depths[idx];
                float depthB = input_depths[other_idx];
                output_depths[idx] = blend(depthA, depthB);  // Multiple threads write to the same address
            }
        }
    }
}
