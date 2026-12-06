// task: Frame rate conversion (simple frame blending, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input1,
    const float* input2,
    int width,
    int height,
    float blendFactor
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx1 = y * width + x;
        long long idx2 = idx1;

        output[idx1] = interpolate(input1[idx1], input2[idx1], blendFactor);
        output[idx1] += blockIdx.x;  // Introduce WAW race
    }
}
